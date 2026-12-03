"""Copy first, pin on reuse: the same query on the same Arrow IPC file, run again and again in one
process, three ways:

  before  an earlier library build, which maps the file anew for every query and copies every read
          (only when a fourth argument names that build);
  off     this build with ARROWMETAL_IPC_PIN=0: the file stays mapped between queries, every read copies;
  on      this build: a region read twice is wrapped in the background and served from the kept wrapper
          from then on.

One worker process per side and per query, so nothing is kept from an earlier query. The workers run
the query in turn, the order rotating; every run is printed. Run 1 and run 2 are reported on their
own (with the policy on, run 2 is the one that shares the machine with the background wrap); the
"later" figure is the median of runs 3 to 11. The file is four columns (a int64, b float64, c int64 with
1,000 distinct values, d float64) in batches of `batch` rows, written by pyarrow on the first run.

    PYTHONPATH=python python Benchmarks/ipc_pin_bench.py [rows] [batch] [file] [before.dylib]

Numbers from a run while other work shares the machine are provisional; publish only a quiet rerun.
"""
import json, os, statistics as st, subprocess, sys, tempfile

WORKER = r'''
import json, resource, sys, time
import arrowmetal as am
Q = {"sum(b)": lambda s: s.sum("b"),
     "filter(a > 2^39).sum(d)": lambda s: s.filter(am.col("a") > (1 << 39)).sum("d"),
     "group_by(c).sum(b)": lambda s: s.group_by("c").sum("b"),
     "count()": lambda s: s.count()}
def digest(r):
    try:
        import pyarrow as pa
        t = r.to_arrow() if hasattr(r, "to_arrow") else r
        if isinstance(t, pa.Table):
            t = t.sort_by([(t.column_names[0], "ascending")])
            return [t.num_rows, str(pa.compute.sum(t.column(t.num_columns - 1)).as_py())]
    except Exception as e:
        return "digest failed: " + repr(e)
    return repr(r)
for line in sys.stdin:
    path, name, prefetch = json.loads(line)
    r0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.perf_counter()
    s = am.scan_ipc(path, prefetch=prefetch); r = Q[name](s)
    w = time.perf_counter() - t0; r1 = resource.getrusage(resource.RUSAGE_SELF)
    print(json.dumps({"wall": w, "read": s.stats["read_s"], "gpu": s.stats["gpu_s"],
                      "cpu": (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime),
                      "faults": r1.ru_minflt - r0.ru_minflt, "maxrss": r1.ru_maxrss, "result": digest(r)}), flush=True)
'''

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 40_000_000
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else os.path.join(tempfile.gettempdir(), f"arrowmetal_ipc_pin_{rows}_{batch}.arrow")
before = sys.argv[4] if len(sys.argv) > 4 else None
if not os.path.exists(path):
    import numpy as np, pyarrow as pa
    r = np.random.default_rng(7)
    schema = pa.schema([("a", pa.int64()), ("b", pa.float64()), ("c", pa.int64()), ("d", pa.float64())])
    with pa.ipc.new_file(path, schema) as w:
        for _ in range(rows // batch):
            w.write_batch(pa.record_batch([pa.array(r.integers(0, 1 << 40, batch)), pa.array(r.random(batch)),
                                           pa.array(r.integers(0, 1000, batch)), pa.array(r.random(batch))], schema=schema))

def worker(side):
    env = dict(os.environ, ARROWMETAL_IPC_PIN="0" if side == "off" else "1")
    if side == "before": env["ARROWMETAL_LIB"] = before
    return subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)

print(f"{rows:,} rows in batches of {batch:,}, 4 columns, {os.path.getsize(path) / 1e6:.0f} MB; 11 runs per side in one process, sides alternating")
RUNS = 11
for name in ("sum(b)", "filter(a > 2^39).sum(d)", "group_by(c).sum(b)", "count()"):
    for prefetch in (3, 0):
        sides = (["before"] if before else []) + ["off", "on"]
        W = {k: worker(k) for k in sides}
        runs = {k: [] for k in sides}
        for i in range(RUNS):
            for k in sides[i % len(sides):] + sides[:i % len(sides)]:
                W[k].stdin.write(json.dumps([path, name, prefetch]) + "\n"); W[k].stdin.flush()
                runs[k].append(json.loads(W[k].stdout.readline()))
        for p in W.values(): p.stdin.close(); p.wait()
        same = all(r["result"] == runs["off"][0]["result"] for k in runs for r in runs[k])
        print(f"\n{name}  prefetch={prefetch}  every result equal: {same}")
        for k in sides:
            later = runs[k][2:]
            m = {f: st.median(r[f] for r in later) for f in ("wall", "read", "gpu", "cpu", "faults")}
            print(f"  {k:6s} run 1 {runs[k][0]['wall']:.3f} s  run 2 {runs[k][1]['wall']:.3f} s  later: wall {m['wall']:.3f} s (best {min(r['wall'] for r in later):.3f})"
                  f"  read {m['read']:.3f}  gpu {m['gpu']:.3f}  CPU {m['cpu']:.3f}  faults {int(m['faults']):,}  max RSS {runs[k][-1]['maxrss'] / 1048576:.0f} MiB")
            print("          all: " + " ".join(f"{r['wall']:.3f}" for r in runs[k]))
        w = {k: [r["wall"] for r in runs[k][2:]] for k in sides}
        for a, b in ([("before", "off"), ("before", "on")] if before else []) + [("off", "on")]:
            print(f"  later runs, {a} against {b}: median {st.median(w[a]) / st.median(w[b]):.2f}x, best against best {min(w[a]) / min(w[b]):.2f}x")
