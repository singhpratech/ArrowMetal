"""ArrowMetal's Arrow IPC source reading every column of a batch against reading only the columns
the query uses.

Two library builds are compared on the same file: one worker process per build, each given the same
query in turn with the order alternating, so both sides see the same machine state. 2 warm-ups, then 9
recorded runs, every run printed. The file is four columns (a int64, b float64, c int64 with 1,000
distinct values, d float64) written by pyarrow in batches of 1,000,000 rows; it is created on the first
run. `prefetch=3` is the default pipeline (a reader thread ahead of the GPU stage), `prefetch=0` reads
on the query's own thread.

    PYTHONPATH=python python Benchmarks/ipc_projection_bench.py <before.dylib> <after.dylib> [rows] [file]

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
        t = r.to_arrow() if hasattr(r, "to_arrow") else r
        import pyarrow as pa
        if isinstance(t, pa.Table):
            t = t.sort_by([(t.column_names[0], "ascending")])
            return [t.num_rows] + [str(c.as_py()) for c in t.slice(0, 3).column(t.num_columns - 1)] + [str(pa.compute.sum(t.column(t.num_columns - 1)).as_py())]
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
                      "faults": r1.ru_minflt - r0.ru_minflt, "result": digest(r)}), flush=True)
'''

before, after = sys.argv[1:3]
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 40_000_000
path = sys.argv[4] if len(sys.argv) > 4 else os.path.join(tempfile.gettempdir(), f"arrowmetal_ipc_projection_{rows}.arrow")
if not os.path.exists(path):
    import numpy as np, pyarrow as pa
    r = np.random.default_rng(7); batch = 1_000_000
    schema = pa.schema([("a", pa.int64()), ("b", pa.float64()), ("c", pa.int64()), ("d", pa.float64())])
    with pa.ipc.new_file(path, schema) as w:
        for _ in range(rows // batch):
            w.write_batch(pa.record_batch([pa.array(r.integers(0, 1 << 40, batch)), pa.array(r.random(batch)),
                                           pa.array(r.integers(0, 1000, batch)), pa.array(r.random(batch))], schema=schema))
def worker(lib):
    env = dict(os.environ, ARROWMETAL_LIB=lib)
    return subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
W = {"before": worker(before), "after": worker(after)}
def ask(k, name, prefetch):
    W[k].stdin.write(json.dumps([path, name, prefetch]) + "\n"); W[k].stdin.flush()
    return json.loads(W[k].stdout.readline())

print(f"{rows:,} rows, 4 columns, {os.path.getsize(path) / 1e6:.0f} MB; 2 warm-ups then 9 runs, sides alternating")
for name in ("sum(b)", "filter(a > 2^39).sum(d)", "group_by(c).sum(b)", "count()"):
    for prefetch in (3, 0):
        runs = {"before": [], "after": []}
        for i in range(11):
            for k in (("before", "after") if i % 2 == 0 else ("after", "before")):
                x = ask(k, name, prefetch)
                if i >= 2: runs[k].append(x)
        same = runs["before"][0]["result"] == runs["after"][0]["result"]
        print(f"\n{name}  prefetch={prefetch}  results equal: {same}  ({runs['after'][0]['result']})")
        for k in ("before", "after"):
            m = {f: st.median(r[f] for r in runs[k]) for f in ("wall", "read", "gpu", "cpu", "faults")}
            walls = " ".join(f"{r['wall']:.3f}" for r in runs[k])
            print(f"  {k:6s} wall {m['wall']:.3f} s (best {min(r['wall'] for r in runs[k]):.3f})  read {m['read']:.3f}  gpu {m['gpu']:.3f}  CPU {m['cpu']:.3f}  faults {int(m['faults']):,}   all: {walls}")
        b, a = st.median(r["wall"] for r in runs["before"]), st.median(r["wall"] for r in runs["after"])
        print(f"  median {b / a:.2f}x, best against best {min(r['wall'] for r in runs['before']) / min(r['wall'] for r in runs['after']):.2f}x")
for p in W.values(): p.stdin.close(); p.wait()
