import XCTest
@testable import ArrowMetal

/// Copy first, pin on reuse: a region of a mapped Arrow IPC file is copied the first times it is read and
/// served from a kept wrapper of the file's own pages after that, with the same values either way.
final class PinnedFileRegionsTests: XCTestCase {
    private var saved = PinnedFileRegions.Policy()

    override func setUp() {
        saved = PinnedFileRegions.shared.policy
        PinnedFileRegions.shared.reset()
    }

    override func tearDown() {
        PinnedFileRegions.shared.reset()
        PinnedFileRegions.shared.policy = saved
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

    func testTheBudgetDropsTheLeastRecentlyUsedWrappers() throws {
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let batches = try (0..<4).map { try sample(rows: 40_000, seed: $0) }
        try ArrowIPCWriter.write(batches, to: url)
        // Room for about one 320,000-byte column.
        policy(min: 64 << 10, reads: 1, synchronous: true, budget: 400_000)
        let reader = try ArrowIPCReader(url: url)
        XCTAssertEqual(try encoded(try reader.readAll()), try encoded(batches))
        let s = PinnedFileRegions.shared.stats
        XCTAssertGreaterThan(s.pins, 1)
        XCTAssertGreaterThan(s.drops, 0)
        XCTAssertLessThanOrEqual(s.pinnedBytes, 400_000)
        // Dropping everything leaves reads working, as copies.
        PinnedFileRegions.shared.dropAll()
        XCTAssertEqual(PinnedFileRegions.shared.stats.pinnedBytes, 0)
        XCTAssertEqual(try encoded(try ArrowIPCReader(url: url).readAll()), try encoded(batches))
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
