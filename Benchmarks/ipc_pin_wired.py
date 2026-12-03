"""System wired memory and this process's footprint while every column of an Arrow IPC file is summed
four times over, with the pin-on-reuse policy on (default) or off (ARROWMETAL_IPC_PIN=0).

    PYTHONPATH=python python Benchmarks/ipc_pin_wired.py <file.arrow with columns a, b, c, d>
"""
import subprocess, sys, time, os
import arrowmetal as am
def wired():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for l in out.splitlines():
        if "wired down" in l: return int(l.split(":")[1].strip().rstrip(".")) * 16384 / 1048576
def foot():
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    return [l.strip() for l in out.splitlines() if "phys_footprint:" in l or "TOTAL" in l][:2]
p = sys.argv[1]
w0 = wired(); print("pin", os.environ.get("ARROWMETAL_IPC_PIN", "1"), "| wired before: %.0f MiB" % w0)
for i in range(4):
    for c in ("a", "b", "c", "d"): am.scan_ipc(p).sum(c)
    time.sleep(0.5)
    print("  after round %d (all four columns summed): wired %+.0f MiB" % (i + 1, wired() - w0))
print("  footprint:", foot())
