import Foundation
// Prints every memory pressure event a dispatch source delivers to this process, and every change of
// the system's level as `kern.memorystatus_vm_pressure_level` gives it (1 normal, 2 warning, 4 critical).
// Run it, apply pressure from another terminal (`memory_pressure -l warn`), and compare the two.
//
//   swiftc -O memory_pressure_listen.swift -o memory_pressure_listen
//   ./memory_pressure_listen <label> [MiB to allocate and fill first = 0] [seconds to run = 110]
setvbuf(stdout, nil, _IOLBF, 0)
let label = CommandLine.arguments[1]
let mib = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : 0
var hold: UnsafeMutableRawPointer? = nil
if mib > 0 { hold = malloc(mib << 20); arc4random_buf(hold, mib << 20) }
let start = Date()
func level() -> Int32 { var v: Int32 = 0; var n = MemoryLayout<Int32>.size; sysctlbyname("kern.memorystatus_vm_pressure_level", &v, &n, nil, 0); return v }
let q = DispatchQueue(label: "listen", qos: .utility)
let src = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: q)
src.setEventHandler {
    let e = src.data
    print(String(format: "%@ t=%.1f EVENT %@%@%@ (system level %d)", label, Date().timeIntervalSince(start),
                 e.contains(.normal) ? "normal " : "", e.contains(.warning) ? "warning " : "", e.contains(.critical) ? "critical " : "", level()))
}
src.resume()
var last: Int32 = -1
Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in
    let l = level()
    if l != last { print(String(format: "%@ t=%.1f system level now %d", label, Date().timeIntervalSince(start), l)); last = l }
    if Date().timeIntervalSince(start) > Double(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "110")! { exit(0) }
}
RunLoop.main.run()
