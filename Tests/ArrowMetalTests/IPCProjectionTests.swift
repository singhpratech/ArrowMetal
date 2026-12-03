import XCTest
@testable import ArrowMetal

/// Reading only some of an Arrow IPC source's columns: the columns left out are stepped over (their
/// buffers neither copied nor decompressed), and the ones kept are exactly what a full read returns.
final class IPCProjectionTests: XCTestCase {

    private func temporaryFile(_ ext: String = "arrow") -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("arrowmetal-proj-\(UUID().uuidString).\(ext)")
    }

    private func python() throws -> String {
        let candidates = [ProcessInfo.processInfo.environment["ARROWMETAL_PYTHON"], "/opt/homebrew/bin/python3",
                          "/usr/local/bin/python3", "/usr/bin/python3"].compactMap { $0 }
        for c in candidates where FileManager.default.isExecutableFile(atPath: c) {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: c)
            p.arguments = ["-c", "import pyarrow"]
            p.standardOutput = FileHandle.nullDevice
            p.standardError = FileHandle.nullDevice
            try p.run(); p.waitUntilExit()
            if p.terminationStatus == 0 { return c }
        }
        throw XCTSkip("no python3 with pyarrow found (set ARROWMETAL_PYTHON to one)")
    }

    private func runPython(_ script: String, _ arguments: [String]) throws -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: try python())
        p.arguments = ["-c", script] + arguments
        let out = Pipe(), err = Pipe()
        p.standardOutput = out
        p.standardError = err
        try p.run()
        let data = out.fileHandleForReading.readDataToEndOfFile()
        let errors = err.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            throw NSError(domain: "pyarrow", code: Int(p.terminationStatus), userInfo: [
                NSLocalizedDescriptionKey: String(String(decoding: errors, as: UTF8.self).suffix(600))])
        }
        return String(decoding: data, as: UTF8.self)
    }

    private func sample(rows n: Int, seed: Int = 0) throws -> MetalRecordBatch {
        func opt<T>(_ i: Int, _ v: T) -> T? { i % 3 == 1 ? nil : v }
        let strings: [String?] = (0..<n).map { i in i % 4 == 1 ? nil : (i % 4 == 2 ? "" : "row-\(seed + i)-héllo") }
        return try MetalRecordBatch(names: ["a", "s", "b", "t", "c"], columns: [
            .int64(try MetalArray<Int64>((0..<n).map { opt($0, Int64($0 + seed) * 1_000_003) })),
            .string(try MetalStringArray(strings)),
            .float64(try MetalArray<Double>((0..<n).map { Double($0) * 0.25 - Double(seed) })),
            .string(try MetalStringArray((0..<n).map { "t\($0 % 7)" })),
            .int32(try MetalArray<Int32>((0..<n).map { opt($0, Int32($0 % 13)) })),
        ])
    }

    /// The bytes our own writer produces for one column: a comparison that covers every buffer of every
    /// type the writer knows, nested ones included.
    private func encoded(_ column: AnyMetalArray, _ name: String) throws -> Data {
        try ArrowIPCWriter.encode([try MetalRecordBatch(names: [name], columns: [column])], format: .stream)
    }

    /// Every single column, every pair and the whole set of `names`, projected, against the full read.
    private func checkProjections(_ make: () throws -> ArrowIPCReader, label: String,
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        let full = try make()
        let names = full.schema.fields.map(\.name)
        guard Set(names).count == names.count else { return }      // duplicate names: nothing to select by
        let fullBatches = try full.readAll()
        var subsets: [[String]] = names.map { [$0] }
        for i in names.indices { for j in names.indices where j > i { subsets.append([names[i], names[j]]) } }
        subsets.append(names)
        if subsets.count > 60 { subsets = Array(subsets.prefix(60)) }
        for subset in subsets {
            let reader = try make()
            reader.columnProjection = Set(subset)
            XCTAssertEqual(reader.schema.fields.map(\.name), names, "\(label): the schema stays whole", file: file, line: line)
            for (index, expected) in fullBatches.enumerated() {
                let got = try reader.batch(at: index)
                XCTAssertEqual(got.names, names.filter(subset.contains), "\(label) \(subset)", file: file, line: line)
                XCTAssertEqual(got.length, expected.length, "\(label) \(subset)", file: file, line: line)
                for name in got.names {
                    XCTAssertEqual(try encoded(got[name]!, name), try encoded(expected[name]!, name),
                                   "\(label): column '\(name)' of batch \(index), reading \(subset)", file: file, line: line)
                }
            }
        }
    }

    func testProjectedColumnsEqualTheFullRead() throws {
        let batches = [try sample(rows: 257), try sample(rows: 64, seed: 9), try sample(rows: 1, seed: 3)]
        for format in [ArrowIPCFormat.stream, .file] {
            let data = try ArrowIPCWriter.encode(batches, format: format)
            try checkProjections({ try ArrowIPCReader(data: data) }, label: "\(format)")
        }
    }

    func testAProjectionNamingNoColumnKeepsTheFirstSoTheRowCountSurvives() throws {
        let data = try ArrowIPCWriter.encode([try sample(rows: 40)], format: .file)
        let reader = try ArrowIPCReader(data: data)
        reader.columnProjection = ["not a column"]
        let b = try reader.batch(at: 0)
        XCTAssertEqual(b.names, ["a"])
        XCTAssertEqual(b.length, 40)
        reader.columnProjection = []
        XCTAssertEqual(try reader.batch(at: 0).names, ["a"])
        reader.columnProjection = nil
        XCTAssertEqual(try reader.batch(at: 0).names, ["a", "s", "b", "t", "c"])
    }

    /// Nested, dictionary, view, decimal and compressed columns written by pyarrow, little and big endian.
    func testProjectionOverPyarrowTypes() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("arrowmetal-proj-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let script = """
        import sys, decimal, pyarrow as pa
        d = sys.argv[1]
        def batch(b, n):
            r = range(n)
            cols = {
              "i": pa.array([None if i % 4 == 1 else i + b for i in r], pa.int64()),
              "lst": pa.array([None if i % 5 == 2 else list(range(i % 4)) for i in r], pa.list_(pa.int32())),
              "s": pa.array([None if i % 3 == 1 else "v-%d-%d-日本" % (b, i) for i in r], pa.string()),
              "st": pa.array([None if i % 6 == 3 else {"x": i, "y": "y%d" % i} for i in r], pa.struct([("x", pa.int16()), ("y", pa.string())])),
              "dict": pa.DictionaryArray.from_arrays(pa.array([None if i % 9 == 4 else i % 3 for i in r], pa.int8()), pa.array(["k0", "k1", "k2"])),
              "sv": pa.array([None if i % 4 == 0 else ("long string view value number %d" % i if i % 2 else "sv%d" % i) for i in r], pa.string_view()),
              "f": pa.array([i * 0.5 for i in r], pa.float32()),
              "dec": pa.array([None if i % 7 == 0 else decimal.Decimal(i) / 100 for i in r], pa.decimal128(12, 2)),
              "ll": pa.array([[["a%d" % i] * (i % 2)] * (i % 3) for i in r], pa.list_(pa.list_(pa.string()))),
              "fsl": pa.array([None if i % 5 == 0 else [i, i + 1] for i in r], pa.list_(pa.int64(), 2)),
              "ls": pa.array([None if i % 3 == 0 else "L%d" % i for i in r], pa.large_string()),
              "bv": pa.array([None if i % 4 == 2 else bytes([i % 251]) * (i % 20) for i in r], pa.binary_view()),
              "flag": pa.array([None if i % 5 == 4 else i % 2 == 0 for i in r], pa.bool_()),
              "ts": pa.array([1700000000000 + i for i in r], pa.timestamp("ms")),
            }
            return pa.record_batch(list(cols.values()), names=list(cols.keys()))
        batches = [batch(0, 200), batch(7, 33), batch(3, 0)]
        for name, opts in [("plain", {}), ("lz4", {"compression": "lz4"}), ("zstd", {"compression": "zstd"})]:
            try:
                o = pa.ipc.IpcWriteOptions(**opts)
            except Exception:
                continue
            with pa.ipc.new_file(d + "/" + name + ".arrow", batches[0].schema, options=o) as w:
                for b in batches: w.write_batch(b)
            with pa.ipc.new_stream(d + "/" + name + ".arrows", batches[0].schema, options=o) as w:
                for b in batches: w.write_batch(b)
        print("ok")
        """
        // Run outside the assertion: an XCTSkip thrown inside XCTAssertEqual counts as a failure.
        let out = try runPython(script, [dir.path])
        XCTAssertEqual(out.trimmingCharacters(in: .whitespacesAndNewlines), "ok")
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        XCTAssertGreaterThanOrEqual(files.count, 2)
        var checked = 0
        for url in files {
            let data = try Data(contentsOf: url)
            do { _ = try ArrowIPCReader(data: data).readAll() } catch {
                // ZSTD without libzstd on this machine: the full read cannot be the reference.
                if url.lastPathComponent.hasPrefix("zstd") { continue }
                throw error
            }
            try checkProjections({ try ArrowIPCReader(data: data) }, label: url.lastPathComponent)
            checked += 1
        }
        XCTAssertGreaterThanOrEqual(checked, 4)
    }

    /// A directory of IPC files of any shape (`ARROWMETAL_IPC_CORPUS`): wherever the full read works,
    /// every projection of it must agree.
    func testProjectionOverACorpus() throws {
        guard let path = ProcessInfo.processInfo.environment["ARROWMETAL_IPC_CORPUS"] else {
            throw XCTSkip("ARROWMETAL_IPC_CORPUS is not set")
        }
        let files = try FileManager.default.contentsOfDirectory(at: URL(fileURLWithPath: path), includingPropertiesForKeys: nil)
            .filter { ["arrow", "arrows"].contains($0.pathExtension) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var checked = 0, unreadable = 0, unwritable = 0
        for url in files {
            let data = try Data(contentsOf: url)
            let batches: [MetalRecordBatch]
            do { batches = try ArrowIPCReader(data: data).readAll() } catch { unreadable += 1; continue }
            // The comparison goes through our writer, so a type it cannot write cannot be compared here.
            do {
                for b in batches { for (n, c) in zip(b.names, b.columns) { _ = try encoded(c, n) } }
            } catch { unwritable += 1; continue }
            try checkProjections({ try ArrowIPCReader(data: data) }, label: url.lastPathComponent)
            checked += 1
        }
        print("projection corpus: \(checked) files checked, \(unreadable) not readable in full, \(unwritable) not comparable")
        XCTAssertGreaterThan(checked, 0)
    }

    /// The streaming terminals tell the source what they read, and get the same answers.
    func testStreamQueriesReadOnlyTheColumnsTheyUse() throws {
        let batches = try (0..<5).map { try sample(rows: 3000, seed: $0 * 17) }
        let url = temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        try ArrowIPCWriter.write(batches, to: url)

        // What reaches the operator.
        let source = try IPCFileSource(url: url)
        source.setColumnProjection(["b", "c"])
        XCTAssertEqual(try source.nextBatch()?.names, ["b", "c"])
        source.close()

        func memory() -> StreamQuery { StreamQuery(source: ChunkedTableSource(batches)) }
        for depth in [0, 3] {
            func file() throws -> StreamQuery { try StreamQuery(ipc: url.path, prefetchDepth: depth) }
            XCTAssertEqual(try file().sum("b")?.asDouble, try memory().sum("b")?.asDouble)
            XCTAssertEqual(try file().count(), 15000)
            XCTAssertEqual(try file().filter(col("c") > 5).count(), try memory().filter(col("c") > 5).count())
            XCTAssertEqual(try file().filter(col("c") > 5).sum("a")?.asInt64, try memory().filter(col("c") > 5).sum("a")?.asInt64)
            XCTAssertEqual(try file().mean("b"), try memory().mean("b"))
            let g = try file().groupBy(["t"], [StreamAggregate(.sum, "b"), StreamAggregate(.count, nil)]).batch
            let m = try memory().groupBy(["t"], [StreamAggregate(.sum, "b"), StreamAggregate(.count, nil)]).batch
            XCTAssertEqual(g?.length, 7)
            XCTAssertEqual(g?.names, m?.names)
            XCTAssertEqual(try file().quantiles("b", [0.5]), try memory().quantiles("b", [0.5]))
            // Whole rows: every column still arrives.
            XCTAssertEqual(try file().filter(col("c") > 11).collect()?.names, ["a", "s", "b", "t", "c"])
            XCTAssertEqual(try file().select(["s", "a"]).collect()?.names, ["s", "a"])
            XCTAssertEqual(try file().select(["s", "a"]).collect()?.length, 15000)
        }
    }
}
