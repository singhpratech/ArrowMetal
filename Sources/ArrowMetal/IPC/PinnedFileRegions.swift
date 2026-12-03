import Foundation
import Metal

// Copy first, pin on reuse.
//
// A buffer of a memory-mapped Arrow IPC file can reach the GPU two ways. It can be copied into a
// shared buffer from the pool, or the mapped pages themselves can be wrapped with
// `makeBuffer(bytesNoCopy:)`. Wrapping is not free: the first time the GPU uses the wrapper the kernel
// makes the file's pages usable by the GPU, and on an M4 Max that costs several times what the copy
// does per byte (docs/FINDINGS.md, round 28). It is paid once per wrapper, though, and the copy is paid
// on every read. So:
//
//   - the first time a region of a file is read, it is copied;
//   - when the same region is read again, it is copied once more, and a background thread wraps its
//     pages and has the GPU touch them, off the query's clock;
//   - from then on a read of that region is the kept wrapper: no copy, no kernel work.
//
// A kept wrapper holds no memory of its own. Its pages are the file's pages in the unified buffer
// cache, wired while the wrapper lives, so dropping one (under memory pressure, or past the budget)
// writes nothing and loses nothing. Readers of one file also share one mapping, which stays for the
// life of the process: a later query finds the file's pages already in its address space instead of
// faulting each one in again, and that alone is the larger part of what a repeated query saves.

/// The kept wrappers of every mapped Arrow IPC file this process reads, and the policy that makes them.
public final class PinnedFileRegions: @unchecked Sendable {
    public static let shared = PinnedFileRegions()

    /// The policy. Read from the environment once; settable for tests and embedders.
    public struct Policy: Sendable {
        /// Off: every read is a copy, as before.
        public var enabled = true
        /// Buffers smaller than this are always copied: a wrapper per small buffer costs more than it saves.
        public var minimumBytes = 1 << 20
        /// A region is wrapped when it has been read this many times.
        public var readsBeforePin = 2
        /// Upper bound on the bytes kept wrapped across all files; the least recently used go first. Kept
        /// wrappers are wired memory (the system's count, not this process's footprint), so the default is
        /// an eighth of physical memory.
        public var budgetBytes = Int(ProcessInfo.processInfo.physicalMemory / 8)
        /// Wrap on the reading thread instead of in the background (tests).
        public var synchronous = false

        public init() {}

        static func fromEnvironment() -> Policy {
            var p = Policy()
            let env = ProcessInfo.processInfo.environment
            if let v = env["ARROWMETAL_IPC_PIN"], ["0", "off", "false", "no"].contains(v.lowercased()) { p.enabled = false }
            if let v = env["ARROWMETAL_IPC_PIN_MIN"].flatMap({ Int($0) }), v >= 0 { p.minimumBytes = v }
            if let v = env["ARROWMETAL_IPC_PIN_READS"].flatMap({ Int($0) }), v >= 1 { p.readsBeforePin = v }
            if let v = env["ARROWMETAL_IPC_PIN_BUDGET"].flatMap({ Int($0) }), v >= 0 { p.budgetBytes = v }
            return p
        }
    }

    /// Counters since the process started (or the last `reset`).
    public struct Stats: Sendable, Equatable {
        /// Reads served by a kept wrapper, and their bytes.
        public var pinnedReads = 0
        public var pinnedReadBytes = 0
        /// Reads of a region large enough to be kept that were copied (first reads, and reads while the wrap was in flight).
        public var copiedReads = 0
        /// Wrappers made, and wrappers dropped (budget, memory pressure, a file that changed).
        public var pins = 0
        public var drops = 0
        /// Bytes and regions kept wrapped now, and files mapped now.
        public var pinnedBytes = 0
        public var pinnedRegions = 0
        public var files = 0
    }

    /// One mapped file. Readers of the same file share the mapping, so a wrapper made for one serves all.
    final class File {
        struct Identity: Hashable { let device: UInt64, inode: UInt64, size: Int64, modifiedNanos: Int64 }
        let identity: Identity
        let data: Data
        let holder: ArrowIPCSourceHolder
        let base: UnsafeRawPointer
        fileprivate var regions: [Int: Region] = [:]
        fileprivate var lastUse: UInt64 = 0

        init(identity: Identity, data: Data) {
            self.identity = identity
            self.data = data
            self.holder = ArrowIPCSourceHolder(data)
            // A mapped `Data` keeps one address for its lifetime; every copy of the value shares the storage.
            self.base = data.withUnsafeBytes { $0.baseAddress! }
        }
    }

    fileprivate final class Region {
        let length: Int
        var reads = 0
        var wrapper: MetalArrowBuffer?
        var inFlight = false
        var lastUse: UInt64 = 0
        init(length: Int) { self.length = length }
    }

    private let lock = NSLock()
    private var policyValue = Policy.fromEnvironment()
    private var files: [File.Identity: File] = [:]
    private var counters = Stats()
    private var clock: UInt64 = 0
    private let work = DispatchQueue(label: "ArrowMetal.pin", qos: .utility)
    private var pressure: DispatchSourceMemoryPressure?
    private var touchQueues: [ObjectIdentifier: MTLCommandQueue] = [:]
    /// How many mapped files are remembered when none of their regions is wrapped.
    private let idleFileLimit = 64

    private init() {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: work)
        source.setEventHandler { [weak self] in self?.dropAll() }
        source.resume()
        pressure = source
    }

    public var policy: Policy {
        get { lock.lock(); defer { lock.unlock() }; return policyValue }
        set { lock.lock(); policyValue = newValue; lock.unlock(); trim() }
    }

    public var stats: Stats {
        lock.lock(); defer { lock.unlock() }
        var s = counters
        s.files = files.count
        return s
    }

    /// Drops every wrapper and forgets every file and counter. Buffers a query still holds stay valid.
    public func reset() {
        lock.lock()
        files.removeAll()
        counters = Stats()
        lock.unlock()
    }

    /// Drops every kept wrapper (memory pressure). The files stay mapped and their read counts stay.
    public func dropAll() {
        lock.lock()
        for f in files.values {
            for r in f.regions.values where r.wrapper != nil {
                r.wrapper = nil
                counters.drops += 1
            }
        }
        counters.pinnedBytes = 0
        counters.pinnedRegions = 0
        lock.unlock()
    }

    /// Waits for the wraps scheduled so far (tests and benchmarks).
    public func waitForPending() { work.sync {} }

    // MARK: files

    /// The shared mapping of `url`, or nil when the file cannot be identified (the caller maps it itself).
    func open(_ url: URL) throws -> File? {
        var st = stat()
        guard stat(url.path, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG else { return nil }
        let id = File.Identity(device: UInt64(bitPattern: Int64(st.st_dev)), inode: UInt64(st.st_ino), size: Int64(st.st_size),
                               modifiedNanos: Int64(st.st_mtimespec.tv_sec) &* 1_000_000_000 &+ Int64(st.st_mtimespec.tv_nsec))
        lock.lock()
        clock &+= 1
        if let f = files[id] { f.lastUse = clock; lock.unlock(); return f }
        // The same file with another size or time has been rewritten: its wrappers describe bytes that are gone.
        for (key, stale) in files where key.device == id.device && key.inode == id.inode {
            forget(stale, key)
        }
        lock.unlock()

        let data = try Data(contentsOf: url, options: .alwaysMapped)
        // A `Data` this small is stored inline and has no address of its own to wrap.
        guard data.count >= 64, Int64(data.count) == id.size else { return nil }
        let file = File(identity: id, data: data)
        lock.lock()
        defer { lock.unlock() }
        if let f = files[id] { return f }
        file.lastUse = clock
        files[id] = file
        if files.count > idleFileLimit {
            let idle = files.filter { $0.value !== file && !$0.value.regions.values.contains { $0.wrapper != nil || $0.inFlight } }
            if let oldest = idle.min(by: { $0.value.lastUse < $1.value.lastUse }) { forget(oldest.value, oldest.key) }
        }
        return file
    }

    /// Lock held.
    private func forget(_ file: File, _ key: File.Identity) {
        for r in file.regions.values where r.wrapper != nil {
            counters.pinnedBytes -= r.length
            counters.pinnedRegions -= 1
            counters.drops += 1
        }
        file.regions.removeAll()
        files[key] = nil
    }

    // MARK: reads

    /// The kept wrapper for `[offset, offset + length)` of `file`, or nil when this read is to be copied.
    /// Counts the read, and schedules the wrap when the region has now been read often enough.
    func acquire(_ file: File, offset: Int, length: Int, context: MetalContext) -> MetalArrowBuffer? {
        lock.lock()
        let p = policyValue
        guard p.enabled, length >= p.minimumBytes, length > 0, offset >= 0, offset % 8 == 0,
              offset + length <= file.data.count else { lock.unlock(); return nil }
        clock &+= 1
        file.lastUse = clock
        let region: Region
        if let r = file.regions[offset], r.length == length {
            region = r
        } else {
            // A second length at the same offset is another buffer (a narrower read of the same bytes): start over.
            if let old = file.regions[offset], old.wrapper != nil {
                counters.pinnedBytes -= old.length; counters.pinnedRegions -= 1; counters.drops += 1
            }
            region = Region(length: length)
            file.regions[offset] = region
        }
        region.reads += 1
        region.lastUse = clock
        if let w = region.wrapper {
            counters.pinnedReads += 1
            counters.pinnedReadBytes += length
            lock.unlock()
            return w
        }
        counters.copiedReads += 1
        let schedule = !region.inFlight && region.reads >= p.readsBeforePin && length <= p.budgetBytes
        if schedule { region.inFlight = true }
        lock.unlock()

        if schedule {
            if p.synchronous {
                pin(file, region, offset: offset, context: context)
                lock.lock(); let w = region.wrapper; lock.unlock()
                // The read that triggered a synchronous wrap already counted as a copy; it may as well use it.
                return w
            }
            work.async { [weak self] in self?.pin(file, region, offset: offset, context: context) }
        }
        return nil
    }

    /// Wraps the region's pages and has the GPU read from them once, which is when the kernel does its work.
    private func pin(_ file: File, _ region: Region, offset: Int, context: MetalContext) {
        // A few bytes past the end so that a kernel reading a bitmap in 32-bit words stays inside the wrapper.
        let slack = Swift.min(8, file.data.count - (offset + region.length))
        let wrapped = MetalArrowBuffer.wrapCovering(file.base.advanced(by: offset), byteCount: region.length + Swift.max(0, slack),
                                                    keepAlive: file.holder, context: context)
        var made: MetalArrowBuffer? = nil
        if let whole = wrapped {
            touch(whole, context: context)
            made = MetalArrowBuffer(mtl: whole.mtl, byteCount: region.length, offset: whole.offset, keepAlive: file.holder)
        }
        lock.lock()
        region.inFlight = false
        // The file may have been forgotten, or the region replaced, while the wrap was in flight.
        if let w = made, files[file.identity] === file, file.regions[offset] === region {
            region.wrapper = w
            counters.pins += 1
            counters.pinnedBytes += region.length
            counters.pinnedRegions += 1
        }
        lock.unlock()
        trim()
    }

    private func touch(_ buffer: MetalArrowBuffer, context: MetalContext) {
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void am_pin_touch(const device uchar* in [[buffer(0)]], device uint* out [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) { out[0] = in[0]; }
        """
        guard let pipeline = try? context.pipeline(source: source, function: "am_pin_touch", cacheKey: "am_pin_touch"),
              let out = try? MetalArrowBuffer.allocate(byteCount: 4, context: context) else { return }
        lock.lock()
        let key = ObjectIdentifier(context)
        let queue = touchQueues[key] ?? context.device.makeCommandQueue()
        touchQueues[key] = queue
        lock.unlock()
        guard let queue, let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { return }
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(buffer.mtl, offset: buffer.offset, index: 0)
        enc.setBuffer(out.mtl, offset: out.offset, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// Drops the least recently used wrappers until the kept bytes fit the budget.
    private func trim() {
        lock.lock()
        defer { lock.unlock() }
        let budget = policyValue.enabled ? policyValue.budgetBytes : 0
        guard counters.pinnedBytes > budget else { return }
        var kept: [(use: UInt64, region: Region)] = []
        for f in files.values { for r in f.regions.values where r.wrapper != nil { kept.append((r.lastUse, r)) } }
        kept.sort { $0.use < $1.use }
        for (_, r) in kept where counters.pinnedBytes > budget {
            r.wrapper = nil
            counters.pinnedBytes -= r.length
            counters.pinnedRegions -= 1
            counters.drops += 1
        }
    }
}
