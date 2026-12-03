import Foundation
import ArrowMetal

// Copy first, pin on reuse, watched while the system runs short of memory, and when the data read is
// larger than the budget. Sums every column of an Arrow IPC file (columns a, b, c, d, as written by
// Benchmarks/ipc_pin_bench.py) again and again for a number of seconds and prints one line per cycle:
// the cycle's time, the system's memory pressure level (1 normal, 2 warning, 4 critical) and free
// percentage, the change in system wired memory, the policy's counters, this process's CPU time, and
// how many cycles returned a different sum from the first.
//
// Real memory pressure comes from a second terminal: `memory_pressure -l warn`, stopped after a while.
//
//   swift build -c release --build-system native --product ArrowMetalC
//   R=.build/arm64-apple-macosx/release
//   swiftc -O -I $R/Modules -Xcc -fmodule-map-file=$R/CArrowABI.build/module.modulemap \
//       -Xcc -fmodule-map-file=$R/CArrowMetalCopy.build/module.modulemap -L $R -lArrowMetalC \
//       -Xlinker -rpath -Xlinker $PWD/$R Benchmarks/ipc_pin_pressure.swift -o ipc_pin_pressure
//   ./ipc_pin_pressure <file.arrow> <seconds> [pause between cycles, seconds = 0.2]
//   ARROWMETAL_IPC_PIN=0 ... and ARROWMETAL_IPC_PIN_BUDGET=<bytes> ... for the other sides.
func wiredMiB() -> Double {
    var stats = vm_statistics64()
    var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &stats) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
    }
    return kr == KERN_SUCCESS ? Double(stats.wire_count) * Double(vm_kernel_page_size) / 1048576 : -1
}
func sysctlInt(_ name: String) -> Int32 {
    var v: Int32 = 0; var n = MemoryLayout<Int32>.size
    return sysctlbyname(name, &v, &n, nil, 0) == 0 ? v : -1
}
func cpu() -> (user: Double, sys: Double) {
    var r = rusage(); getrusage(RUSAGE_SELF, &r)
    return (Double(r.ru_utime.tv_sec) + Double(r.ru_utime.tv_usec) / 1e6, Double(r.ru_stime.tv_sec) + Double(r.ru_stime.tv_usec) / 1e6)
}
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let seconds = Double(CommandLine.arguments[2])!
let pause = CommandLine.arguments.count > 3 ? Double(CommandLine.arguments[3])! : 0.2
let cols = ["a", "b", "c", "d"]
var expected: [ExprScalar?] = []
var mismatches = 0, cycles = 0
let start = Date()
let w0 = wiredMiB()
print("policy enabled=\(PinnedFileRegions.shared.policy.enabled) min=\(PinnedFileRegions.shared.policy.minimumBytes) reads=\(PinnedFileRegions.shared.policy.readsBeforePin) budgetMiB=\(PinnedFileRegions.shared.policy.budgetBytes >> 20) wired0=\(Int(w0))MiB")
print("   t_s cycle_s level free% wired+MiB pins drops keptMiB pinnedReads copiedReads user_s sys_s mismatch")
while Date().timeIntervalSince(start) < seconds {
    let t0 = Date()
    var got: [ExprScalar?] = []
    for c in cols { got.append(try StreamQuery(source: PrefetchingSource(try IPCFileSource(url: url), depth: 3)).sum(c)) }
    let dt = Date().timeIntervalSince(t0)
    if expected.isEmpty { expected = got } else if got != expected { mismatches += 1 }
    cycles += 1
    let s = PinnedFileRegions.shared.stats, c = cpu()
    print(String(format: "%6.2f %7.4f %5d %5d %9.0f %4d %5d %7d %11d %11d %6.2f %5.2f %8d",
                 Date().timeIntervalSince(start), dt, sysctlInt("kern.memorystatus_vm_pressure_level"), sysctlInt("kern.memorystatus_level"),
                 wiredMiB() - w0, s.pins, s.drops, s.pinnedBytes >> 20, s.pinnedReads, s.copiedReads, c.user, c.sys, mismatches))
    fflush(stdout)
    if pause > 0 { usleep(useconds_t(pause * 1e6)) }
}
print("cycles \(cycles) mismatches \(mismatches) expected \(expected)")
