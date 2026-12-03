import XCTest
@testable import ArrowMetal

/// Copy first, pin on reuse: a region of a mapped Arrow IPC file is copied the first times it is read and
/// served from a kept wrapper of the file's own pages after that, with the same values either way.
final class PinnedFileRegionsTests: XCTestCase {
    private var saved = PinnedFileRegions.Policy()
    private var savedLevel: () -> Int32? = { nil }
    private var savedHold = 0.0

    override func setUp() {
        saved = PinnedFileRegions.shared.policy
        savedLevel = PinnedFileRegions.shared.pressureLevel
        savedHold = PinnedFileRegions.shared.pressureHold
        // The machine's own memory pressure is not part of these tests.
        PinnedFileRegions.shared.pressureLevel = { 1 }
        PinnedFileRegions.shared.reset()
    }

    override func tearDown() {
        PinnedFileRegions.shared.reset()
        PinnedFileRegions.shared.policy = saved
        PinnedFileRegions.shared.pressureLevel = savedLevel
        PinnedFileRegions.shared.pressureHold = savedHold
    }

    private func temporaryFile() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("arrowmetal-pin-\(UUID().uuidString).arrow")
    }

    private func sample(rows n: Int, seed: Int) throws -> MetalRecordBatch {
        func opt<T>(_ i: Int, _ v: T) -> T? { i % 3 == 1 ? nil : v }
        return try MetalRecordBatch(names: ["a", "b", "s", "c"], columns: [
            .int64(try MetalArray<Int64>((0..<n).map { opt($0, Int64($0 + seed) * 1_000_003) })),
            .float64(try MetalArray<Double>((0..<n).map { Double($0) * 0.25 - Double(seed) })),
            .string(try MetalStringArray((0..<n).map { $0 % 4 == 1 ? nil : "row-\(seed + $0)-héllo" })),
            .int32(try MetalArray<Int32>((0..<n).map { Int32($0 % 13) })),
        ])
    }

    private func encoded(_ batches: [MetalRecordBatch]) throws -> Data {
        try ArrowIPCWriter.encode(batches, format: .stream)
    }

    private func policy(min: Int, reads: Int = 2, synchronous: Bool = false, budget: Int? = nil) {
        var p = PinnedFileRegions.Policy()
        p.enabled = true
        p.minimumBytes = min
        p.readsBeforePin = reads
        p.synchronous = synchronous
        if let budget { p.budgetBytes = budget }
        PinnedFileRegions.shared.policy = p
    }

    func testFirstTwoReadsCopyAndLaterReadsUseTheKeptWrapper() throws {
        let batches = try (0..<3).map { try sample(rows: 40_000, seed: $0 * 11) }
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try ArrowIPCWriter.write(batches, to: url)
        let expected = try encoded(batches)
        policy(min: 64 << 10)
        let pins = PinnedFileRegions.shared

        // First read: every region is copied, nothing is scheduled.
        var reader = try ArrowIPCReader(url: url)
        XCTAssertEqual(try encoded(try reader.readAll()), expected)
        XCTAssertFalse(reader.lastBatchWasZeroCopy)
        pins.waitForPending()
        XCTAssertEqual(pins.stats.pins, 0)
        XCTAssertEqual(pins.stats.pinnedReads, 0)
        let large = pins.stats.copiedReads
        XCTAssertGreaterThan(large, 0)

        // Second read: copied again, and the wraps are made in the background.
        reader = try ArrowIPCReader(url: url)
        XCTAssertEqual(try encoded(try reader.readAll()), expected)
        pins.waitForPending()
        XCTAssertEqual(pins.stats.pins, large)
        XCTAssertEqual(pins.stats.pinnedRegions, large)
        XCTAssertEqual(pins.stats.pinnedReads, 0)
        XCTAssertGreaterThan(pins.stats.pinnedBytes, 0)

        // Third and later reads: the kept wrappers, and the same values.
        for round in 1...3 {
            reader = try ArrowIPCReader(url: url)
            let got = try reader.readAll()
            XCTAssertTrue(reader.lastBatchWasZeroCopy)
            XCTAssertEqual(try encoded(got), expected)
            XCTAssertEqual(pins.stats.pinnedReads, large * round)
            XCTAssertEqual(pins.stats.copiedReads, large * 2)
        }
        XCTAssertEqual(pins.stats.files, 1)
    }

    /// The system's memory pressure level is read, not waited for: above normal, every wrapper is dropped
    /// and none is made, and wrapping starts again only when the level has been normal for the hold.
    func testWrappersAreDroppedAndNoneMadeWhileTheSystemIsShortOfMemory() throws {
        let batches = try (0..<2).map { try sample(rows: 40_000, seed: $0 * 5) }
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try ArrowIPCWriter.write(batches, to: url)
        let expected = try encoded(batches)
        policy(min: 64 << 10, synchronous: true)
        let pins = PinnedFileRegions.shared
        pins.pressureHold = 0.3
        func read() throws -> Bool {
            let reader = try ArrowIPCReader(url: url)
            XCTAssertEqual(try encoded(try reader.readAll()), expected)
            return reader.lastBatchWasZeroCopy
        }

        _ = try read()
        _ = try read()
        XCTAssertTrue(try read())
        let kept = pins.stats.pinnedRegions
        XCTAssertGreaterThan(kept, 0)
        XCTAssertGreaterThan(pins.stats.pinnedBytes, 0)

        // Warning level: the next look drops everything, and reads copy without wrapping anything.
        let level = Level(2)
        pins.pressureLevel = { level.value }
        XCTAssertFalse(pins.checkPressure())
        XCTAssertEqual(pins.stats.pinnedRegions, 0)
        XCTAssertEqual(pins.stats.pinnedBytes, 0)
        XCTAssertEqual(pins.stats.drops, kept)
        let made = pins.stats.pins
        for _ in 0..<3 { XCTAssertFalse(try read()) }
        XCTAssertEqual(pins.stats.pins, made)
        XCTAssertEqual(pins.stats.pinnedRegions, 0)

        // Back to normal, but inside the hold: still nothing is wrapped.
        level.value = 1
        XCTAssertFalse(try read())
        XCTAssertEqual(pins.stats.pins, made)

        // Normal for longer than the hold: the regions, read often before, are wrapped on the next read.
        Thread.sleep(forTimeInterval: 0.4)
        XCTAssertTrue(pins.checkPressure())
        _ = try read()
        XCTAssertTrue(try read())
        XCTAssertEqual(pins.stats.pinnedRegions, kept)

        // Critical level counts as well.
        level.value = 4
        XCTAssertFalse(pins.checkPressure())
        XCTAssertEqual(pins.stats.pinnedRegions, 0)
        XCTAssertFalse(try read())
    }

    /// A level a closure can read while the test changes it.
    private final class Level: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: Int32
        init(_ v: Int32) { stored = v }
        var value: Int32 {
            get { lock.lock(); defer { lock.unlock() }; return stored }
            set { lock.lock(); stored = newValue; lock.unlock() }
        }
    }

    func testDisabledPolicyAlwaysCopies() throws {
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let batches = [try sample(rows: 40_000, seed: 1)]
        try ArrowIPCWriter.write(batches, to: url)
        var p = PinnedFileRegions.Policy()
        p.enabled = false
        PinnedFileRegions.shared.policy = p
        for _ in 0..<4 {
            let reader = try ArrowIPCReader(url: url)
            XCTAssertEqual(try encoded(try reader.readAll()), try encoded(batches))
            XCTAssertFalse(reader.lastBatchWasZeroCopy)
        }
        PinnedFileRegions.shared.waitForPending()
        XCTAssertEqual(PinnedFileRegions.shared.stats.pins, 0)
    }

    /// A loop that reads more than the budget holds keeps the wrappers that fit and copies the rest. It
    /// does not drop a wrapper that is in use to make another (60 a second, none of them read, when it did).
    func testALoopLargerThanTheBudgetKeepsWhatFitsAndDropsNothing() throws {
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let batches = try (0..<4).map { try sample(rows: 40_000, seed: $0) }
        try ArrowIPCWriter.write(batches, to: url)
        let expected = try encoded(batches)
        // Room for two of the 320,000-byte columns; the file has eight, and more besides.
        policy(min: 64 << 10, synchronous: true, budget: 700_000)
        let pins = PinnedFileRegions.shared
        var afterThree = PinnedFileRegions.Stats()
        for round in 1...8 {
            XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), expected)
            if round == 3 { afterThree = pins.stats }
        }
        let s = pins.stats
        XCTAssertGreaterThan(s.pins, 0)
        XCTAssertEqual(s.drops, 0)
        XCTAssertEqual(s.pins, afterThree.pins)
        XCTAssertEqual(s.pinnedRegions, s.pins)
        XCTAssertLessThanOrEqual(s.pinnedBytes, 700_000)
        XCTAssertGreaterThan(s.pinnedReads, afterThree.pinnedReads)
        XCTAssertGreaterThan(s.copiedReads, afterThree.copiedReads)
        // Dropping everything leaves reads working, as copies.
        pins.dropAll()
        XCTAssertEqual(pins.stats.pinnedBytes, 0)
        XCTAssertEqual(pins.stats.pinnedRegions, 0)
        XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), expected)
    }

    /// A full budget gives way to a region read twice while the kept wrappers were not read at all.
    func testARegionReadTwiceSinceAKeptWrapperWasUsedDisplacesIt() throws {
        let first = temporaryFile(), second = temporaryFile()
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        let a = try (0..<2).map { try sample(rows: 40_000, seed: $0) }
        // The same rows in a second file: its regions have the sizes of the first file's.
        let b = try (0..<2).map { try sample(rows: 40_000, seed: $0) }
        try ArrowIPCWriter.write(a, to: first)
        try ArrowIPCWriter.write(b, to: second)
        policy(min: 64 << 10, synchronous: true)
        let pins = PinnedFileRegions.shared
        for _ in 0..<3 { XCTAssertEqual(try encoded(try ArrowIPCReader(url: first).readAll()), try encoded(a)) }
        let full = pins.stats
        XCTAssertGreaterThan(full.pinnedBytes, 0)
        XCTAssertEqual(full.drops, 0)

        // The budget is exactly what the first file took: nothing of the second fits beside it.
        policy(min: 64 << 10, synchronous: true, budget: full.pinnedBytes)
        XCTAssertEqual(pins.stats.pinnedBytes, full.pinnedBytes)
        // One read of the second file: its regions have been read once, the wrappers stay.
        XCTAssertEqual(try encoded(try ArrowIPCReader(url: second).readAll()), try encoded(b))
        XCTAssertEqual(pins.stats.drops, 0)
        XCTAssertEqual(pins.stats.pins, full.pins)
        // A second read without the first file having been read between: its wrappers give way.
        XCTAssertEqual(try encoded(try ArrowIPCReader(url: second).readAll()), try encoded(b))
        XCTAssertEqual(pins.stats.drops, full.pinnedRegions)
        XCTAssertEqual(pins.stats.pinnedBytes, full.pinnedBytes)
        var reader = try ArrowIPCReader(url: second)
        XCTAssertEqual(try encoded(try reader.readAll()), try encoded(b))
        XCTAssertTrue(reader.lastBatchWasZeroCopy)
        // The first file read again, alternating with the second: neither displaces the other now.
        let settled = pins.stats
        for _ in 0..<3 {
            reader = try ArrowIPCReader(url: first)
            XCTAssertEqual(try encoded(try reader.readAll()), try encoded(a))
            XCTAssertFalse(reader.lastBatchWasZeroCopy)
            reader = try ArrowIPCReader(url: second)
            XCTAssertEqual(try encoded(try reader.readAll()), try encoded(b))
            XCTAssertTrue(reader.lastBatchWasZeroCopy)
        }
        XCTAssertEqual(pins.stats.drops, settled.drops)
        XCTAssertEqual(pins.stats.pins, settled.pins)
    }

    func testAFileWrittenAgainIsReadAfresh() throws {
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        policy(min: 64 << 10, reads: 1, synchronous: true)
        let first = [try sample(rows: 40_000, seed: 5)]
        try ArrowIPCWriter.write(first, to: url)
        for _ in 0..<2 { XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), try encoded(first)) }
        XCTAssertGreaterThan(PinnedFileRegions.shared.stats.pinnedReads, 0)
        let second = [try sample(rows: 50_000, seed: 77), try sample(rows: 10, seed: 3)]
        try ArrowIPCWriter.write(second, to: url)
        for _ in 0..<2 { XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), try encoded(second)) }
    }

    func testStreamedQueriesAgreeAcrossCopiedAndKeptReads() throws {
        let batches = try (0..<4).map { try sample(rows: 50_000, seed: $0 * 7) }
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try ArrowIPCWriter.write(batches, to: url)
        policy(min: 64 << 10)
        func memory() -> StreamQuery { StreamQuery(source: ChunkedTableSource(batches)) }
        let sum = try memory().sum("b")?.asDouble
        let filtered = try memory().filter(col("c") > 5).sum("a")?.asInt64
        let groups = try memory().groupBy(["c"], [StreamAggregate(.sum, "b")]).batch?.length
        for depth in [3, 0] {
            for round in 0..<4 {
                XCTAssertEqual(try StreamQuery(ipc: url.path, prefetchDepth: depth).sum("b")?.asDouble, sum, "round \(round)")
                XCTAssertEqual(try StreamQuery(ipc: url.path, prefetchDepth: depth).filter(col("c") > 5).sum("a")?.asInt64, filtered)
                XCTAssertEqual(try StreamQuery(ipc: url.path, prefetchDepth: depth).groupBy(["c"], [StreamAggregate(.sum, "b")]).batch?.length, groups)
                XCTAssertEqual(try StreamQuery(ipc: url.path, prefetchDepth: depth).collect()?.length, 200_000)
                PinnedFileRegions.shared.waitForPending()
            }
        }
        XCTAssertGreaterThan(PinnedFileRegions.shared.stats.pinnedReads, 0)
    }

    /// Every buffer of every file wrapped on its first read, whatever its size and offset, against plain
    /// copies: the two reads must agree, and no reader path may write into a buffer it was handed.
    func testEveryBufferWrappedAgreesWithEveryBufferCopiedOverACorpus() throws {
        guard let path = ProcessInfo.processInfo.environment["ARROWMETAL_IPC_CORPUS"] else {
            throw XCTSkip("ARROWMETAL_IPC_CORPUS is not set")
        }
        let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: path), includingPropertiesForKeys: nil)
            .filter { ["arrow", "arrows"].contains($0.pathExtension) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var checked = 0, served = 0
        for url in files {
            var off = PinnedFileRegions.Policy()
            off.enabled = false
            PinnedFileRegions.shared.policy = off
            let copied: [MetalRecordBatch]
            do { copied = try ArrowIPCReader(url: url).readAll() } catch { continue }
            guard let expected = try? encoded(copied) else { continue }
            policy(min: 1, reads: 1, synchronous: true)
            let before = PinnedFileRegions.shared.stats.pinnedReads
            for _ in 0..<2 {
                XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), expected, url.lastPathComponent)
            }
            if PinnedFileRegions.shared.stats.pinnedReads > before { served += 1 }
            checked += 1
            PinnedFileRegions.shared.reset()
        }
        print("pin corpus: \(checked) files checked, \(served) with at least one read served by a wrapper")
        XCTAssertGreaterThan(served, 0)
    }
}
