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
//
// The budget is kept by admission, not by eviction alone. A region that would take the kept bytes past
// the budget is wrapped only if enough kept wrappers have gone unread since before its own previous
// read, that is, it has been read twice while they were not read at all; those are dropped for it.
// Otherwise it stays a copy. Dropping the least recently used wrapper for every newcomer, the first
// rule this had, made and dropped about 60 wrappers a second when a loop read slightly more than the
// budget, served no read from a wrapper, and cost more than the copies (docs/FINDINGS.md, round 29).
//
// Memory pressure is read, not waited for. A dispatch memory pressure source is registered, but on
// macOS 27.2 a command-line process was sent no event through 50 s of the system at its warning
// level (docs/FINDINGS.md, round 29). So while any wrapper is kept the system's level
// (`kern.memorystatus_vm_pressure_level`) is read once a second, every wrapper is dropped when it is
// above normal, and nothing is wrapped again until it has been normal for `pressureHold` seconds.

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
        /// A wrap is scheduled or running; its bytes are counted in `reservedBytes` until it ends.
        var inFlight = false
        /// The clock at the latest read, and at the read before it (0 when read once).
        var lastUse: UInt64 = 0
        var previousUse: UInt64 = 0
        init(length: Int) { self.length = length }
    }

    private let lock = NSLock()
    private var policyValue = Policy.fromEnvironment()
    private var files: [File.Identity: File] = [:]
    private var counters = Stats()
    private var clock: UInt64 = 0
    /// The regions that hold a wrapper now.
    private var kept: [ObjectIdentifier: Region] = [:]
    /// Bytes of the wraps scheduled or running.
    private var reservedBytes = 0
    private let work = DispatchQueue(label: "ArrowMetal.pin", qos: .utility)
    private var pressure: DispatchSourceMemoryPressure?
    private var touchQueues: [ObjectIdentifier: MTLCommandQueue] = [:]
    /// The once-a-second read of the system's memory pressure level; runs only while a wrapper is kept.
    private var watch: DispatchSourceTimer?
    /// When the system was last seen above its normal level (uptime nanoseconds), or 0.
    private var lastPressure: UInt64 = 0
    /// Seconds the system has to stay at its normal level after pressure before a region is wrapped again.
    var pressureHold: Double = 30
    /// The system's memory pressure level: 1 normal, 2 warning, 4 critical; nil where it cannot be read
    /// (then only the dispatch source drops the wrappers). Replaceable in tests.
    var pressureLevel: () -> Int32? = {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 ? level : nil
    }
    /// How many mapped files are remembered when none of their regions is wrapped.
    private let idleFileLimit = 64

    private init() {
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: work)
        source.setEventHandler { [weak self] in self?.pressureSeen() }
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
        kept.removeAll()
        counters = Stats()
        lastPressure = 0
        lock.unlock()
    }

    /// Drops every kept wrapper (memory pressure). The files stay mapped and their read counts stay.
    public func dropAll() {
        lock.lock()
        for r in kept.values { release(r) }
        lock.unlock()
    }

    /// Waits for the wraps scheduled so far (tests and benchmarks).
    public func waitForPending() { work.sync {} }

    // MARK: memory pressure

    /// Reads the system's level. Above normal: drops every wrapper and starts the hold. Returns whether a
    /// region may be wrapped now.
    @discardableResult
    func checkPressure() -> Bool {
        if let level = pressureLevel(), level > 1 { pressureSeen(); return false }
        lock.lock(); defer { lock.unlock() }
        guard lastPressure != 0 else { return true }
        return Double(DispatchTime.now().uptimeNanoseconds &- lastPressure) / 1e9 >= pressureHold
    }

    private func pressureSeen() {
        lock.lock()
        lastPressure = DispatchTime.now().uptimeNanoseconds
        lock.unlock()
        dropAll()
    }

    /// Lock held. Starts the once-a-second read when the first wrapper is kept.
    private func startWatch() {
        guard watch == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: work)
        timer.schedule(deadline: .now() + 1, repeating: 1, leeway: .milliseconds(250))
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.checkPressure()
            self.lock.lock()
            // Nothing kept: nothing to give back, so no reason to keep waking up.
            if self.counters.pinnedRegions == 0 { self.watch?.cancel(); self.watch = nil }
            self.lock.unlock()
        }
        timer.resume()
        watch = timer
    }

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

    /// Lock held. Drops the region's wrapper.
    private func release(_ r: Region) {
        guard r.wrapper != nil else { return }
        r.wrapper = nil
        kept[ObjectIdentifier(r)] = nil
        counters.pinnedBytes -= r.length
        counters.pinnedRegions -= 1
        counters.drops += 1
    }

    /// Lock held. Whether `region` may be wrapped within the budget; drops the wrappers it displaces.
    /// A kept wrapper is displaced only when it has not been read since before the region's previous
    /// read (the region was read twice while the wrapper was not read at all).
    private func admit(_ region: Region, budget: Int) -> Bool {
        var over = counters.pinnedBytes + reservedBytes + region.length - budget
        if over <= 0 { return true }
        guard region.length <= budget, region.previousUse != 0 else { return false }
        let colder = kept.values.filter { $0.lastUse < region.previousUse }.sorted { $0.lastUse < $1.lastUse }
        guard colder.reduce(0, { $0 + $1.length }) >= over else { return false }
        for r in colder where over > 0 {
            over -= r.length
            release(r)
        }
        return true
    }

    /// Lock held.
    private func forget(_ file: File, _ key: File.Identity) {
        for r in file.regions.values where r.wrapper != nil { release(r) }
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
            if let old = file.regions[offset] { release(old) }
            region = Region(length: length)
            file.regions[offset] = region
        }
        region.reads += 1
        region.previousUse = region.lastUse
        region.lastUse = clock
        if let w = region.wrapper {
            counters.pinnedReads += 1
            counters.pinnedReadBytes += length
            lock.unlock()
            return w
        }
        counters.copiedReads += 1
        let schedule = !region.inFlight && region.reads >= p.readsBeforePin && admit(region, budget: p.budgetBytes)
        if schedule { region.inFlight = true; reservedBytes += length }
        lock.unlock()

        if schedule, !checkPressure() {
            // The system is short of memory, or was a moment ago: this is not the time to wire more of it.
            lock.lock(); region.inFlight = false; reservedBytes -= length; lock.unlock()
            return nil
        }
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
        // The wrap may have waited behind others; the system's memory may have run short meanwhile.
        guard checkPressure() else {
            lock.lock(); region.inFlight = false; reservedBytes -= region.length; lock.unlock()
            return
        }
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
        reservedBytes -= region.length
        // The file may have been forgotten, or the region replaced, while the wrap was in flight.
        if let w = made, files[file.identity] === file, file.regions[offset] === region {
            region.wrapper = w
            kept[ObjectIdentifier(region)] = region
            counters.pins += 1
            counters.pinnedBytes += region.length
            counters.pinnedRegions += 1
            startWatch()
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

    /// Drops the least recently used wrappers until the kept bytes fit the budget (a budget made smaller, or
    /// the policy turned off; admission keeps the kept bytes within an unchanged budget).
    private func trim() {
        lock.lock()
        defer { lock.unlock() }
        let budget = policyValue.enabled ? policyValue.budgetBytes : 0
        guard counters.pinnedBytes > budget else { return }
        for r in kept.values.sorted(by: { $0.lastUse < $1.lastUse }) where counters.pinnedBytes > budget { release(r) }
    }
}
