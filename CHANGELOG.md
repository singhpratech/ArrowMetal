# Changelog

## Unreleased

- **The package links with the default build system of Swift 6.4.2.** `swift build`, and a package that
  depends on ArrowMetal, failed there with `Undefined symbols: _am_rewrite_views`: that build system merges
  each target into one object first, which makes a hidden C symbol local. The function is now
  `static inline` in its header. The string-view import that uses it measures the same (10,000,000 rows,
  one thread: 26.8 ms to 27.0 ms before, 26.8 ms to 27.3 ms after;
  [Benchmarks/results/view_inline_2026-12-03.csv](Benchmarks/results/view_inline_2026-12-03.csv)).
- **Kept wrappers are given back when the system runs short of memory, and a small budget no longer
  thrashes.** Measured under real memory pressure (`memory_pressure -l warn`, M4 Max, macOS 27.2): the
  memory pressure event the first version waited for did not arrive in 50 s at the warning level, so its
  wrappers stayed wired. The system's level is now read once a second while any wrapper is kept: in two
  runs all 16 wrappers were dropped within a second of the warning level appearing, the queries continued
  as copies (0.041 s and 0.058 s a cycle against 0.020 s), and the wrappers were made again 30 s after the
  level returned to normal; 502 and 524 cycles, 0 with a different result. A loop over 1,220 MiB with a budget of 1,150 MiB used to
  make and drop about 63 wrappers a second and serve almost no read from one (0.040 s to 0.047 s a cycle,
  against 0.042 s to 0.045 s with the policy off); a wrapper is now displaced only by a region read twice
  while it went unread, and the same loop measures 0.020 s to 0.028 s with no wrapper dropped
  ([docs/FINDINGS.md](docs/FINDINGS.md), round 29;
  [Benchmarks/results/ipc_pin_pressure_2026-12-03.txt](Benchmarks/results/ipc_pin_pressure_2026-12-03.txt)).
- **A query on an Arrow IPC file that has been read before reads it faster: copy first, pin on reuse.**
  A file opened with `scan_ipc` stays mapped for the life of the process, so a later query does not fault
  its pages in again. A buffer of 1 MiB or more that is read a second time is also wrapped in the
  background (`makeBuffer(bytesNoCopy:)` over the file's own pages) and served from that kept wrapper from
  the third read on, with no copy. On a 1.28 GB file of four columns (40,000,000 rows in batches of
  10,000,000), a repeated query in one process, main against the kept mapping against the kept mapping with
  wrappers: sum of one column 0.033 s, 0.013 s, 0.009 s; a filter on one column with a sum of another
  0.060 s, 0.020 s, 0.009 s; count 0.032 s, 0.011 s, 0.004 s; a group-by 0.076 s, 0.052 s, 0.044 s. In
  batches of 1,000,000 the GPU stage is the larger part and the wrappers add little to the kept mapping:
  sum 0.033 s, 0.023 s, 0.022 s. The first query on a file is unchanged. Kept wrappers are wired memory,
  about the bytes kept; the bound is an eighth of physical memory (`ARROWMETAL_IPC_PIN_BUDGET`), they are
  dropped under memory pressure, and `ARROWMETAL_IPC_PIN=0` turns the policy off
  ([docs/STREAMING.md](docs/STREAMING.md),
  [Benchmarks/results/ipc_pin_2026-12-03_10m.txt](Benchmarks/results/ipc_pin_2026-12-03_10m.txt)).
- **Streamed Arrow IPC queries read only the columns they use.** An aggregate, group-by or quantile over
  `scan_ipc`, and a sink with a `select`, now tells the source which columns it reads; the buffers of the
  other columns are neither copied nor decompressed. Before, every column of every batch was copied. On a
  1.28 GB file of four columns (40,000,000 rows), old against new with the same results: sum of one column
  0.100 s to 0.029 s (3.4x), count 0.103 s to 0.031 s (3.3x), a filter on one column with a sum of another
  0.097 s to 0.052 s (1.9x), a group-by on one column summing another 0.166 s to 0.157 s (about level; the
  GPU stage is the larger part there). A query that returns whole rows reads every column as before.
  `ArrowIPCReader.columnProjection` and `BatchSource.setColumnProjection` are the Swift entry points
  ([Benchmarks/results/ipc_projection_2026-12-03.txt](Benchmarks/results/ipc_projection_2026-12-03.txt)).
- **The first benchmark from another Mac.** docs/BENCHMARKS.md has a section for results submitted from other
  Macs; its first entry is an Apple M5 Max at 10,000,000 rows on 0.6.1 (#3, submitted by selasley): sum 6.87x,
  filter 3.33x, sort 4.12x and group-by sum 1.46x against the fastest CPU number on each row.
- **The M5 Max at 50,000,000 rows, and its router table.** The same submitter's second run (#3), on the
  table the Mac calibrated for itself: sum 9.91x, filter 7.36x, sort 4.60x and group-by sum 3.92x. The table is
  kept beside the block; on all 48 pairs it measured it chooses the same path as the shipped one.
- **Apache Spark on the GPU.** `spark/` is a Spark SQL extension that runs the filters, projections and
  partial `GROUP BY` directly above a Parquet scan as one GPU stage, translated with Spark's semantics,
  calling the C ABI from Java through the foreign function API; sorts, ungrouped aggregates and plain
  filter/projection stages are opt-in. On Spark 4.3.0, 1,300 random queries: 1,277 with identical rows, 23
  raising on both sides, 0 different. At 50,000,000 rows, each side at its better partition count, a
  1,000,000-group `GROUP BY` measures 2.1x to 2.6x over two recorded runs, 100,000 groups 1.3x to 1.6x, few
  groups about level
  ([docs/SPARK.md](docs/SPARK.md)).

## 0.6.1 — 2026-11-08

Everything below is new in 0.6.1. On M1-generation GPUs, 0.6.0's sorts of 64-bit keys and its privatised
group-bys failed to create their pipelines; the fix is the first outside contribution, by d-polikhranidi
(#1, #2). The Polars engine runs on polars 2.1.0, and the `polars` extra installs `polars>=1.44,<2.2`.

- **Sorts and group-bys compile on M1 GPUs.** The GPU compiler on an M1 Max (macOS 27.2) aborts on a `ulong` joined
  with shifts from two `threadgroup atomic_uint` loads, which `radix_histogram`, `gb_accumulate_priv` and `am_gb_priv`
  did, so every sort of 64-bit keys (Int64, Double, temporal, utf8, binary) and those group-bys failed to create their
  pipelines there. The three join with `as_type<ulong>(uint2(lo, hi))` instead (#1, d-polikhranidi's #2), and so does
  `gs_b_priv`, whose four such loads passed on that machine but had the same shape. GitHub's `macos-15` runner
  refused the same construct: its conformance subset now builds every kernel its 2,000 sampled cases ask for
  (1,868 pass, 81 documented, 0 pipeline failures on 2026-11-08; 496 pass and 1,491 pipeline skips on 2026-11-06).
- **Polars 2.1.0.** `MetalEngine` runs on polars 2.1.0 (IR (16, 0)); `TESTED_POLARS` adds 2.1.0 and the
  `polars` extra installs `polars>=1.44,<2.2`. Polars 2.1 shows engines a join holding a predicate over
  both sides (`join(...).filter(pl.col("x") < pl.col("y"))` becomes one inner join of kind
  `("Inner", "fused_predicate")`): the engine runs it as the join, then the filter; other join kinds
  with a predicate stay with Polars (on 2.0.0 Polars kept such a join from engines). With the 2.0.0
  crossover table, the default on 2.1.0 takes 52 of 107 benchmarked cases at 50,000,000 rows, each
  1.31x to 10.31x faster than the faster Polars 2.1.0 engine, none behind
  (`Benchmarks/results/polars_engine_bench_2026-11-06-polars21.csv`). The engine conformance grid,
  run on 2.0.0 and 2.1.0 for the first time, records the streaming engine's element-wise division of
  frames under 100 rows as a documented divergence (36 cases); 0 unclassified on 1.44.1, 2.0.0 and
  2.1.0 (docs/FINDINGS.md, Round 24).

## 0.6.0 — 2026-11-06

Everything below is new in 0.6.0. The group-count probe of the Polars engine and of `datafusion-arrowmetal`
leaves a group-by whose rows are concentrated on a few of its keys to the CPU engine: on Polars 1.44.1 the
default no longer runs the GPU where it is slower on skewed keys (0.5.0: 13 of 72 cases) and picks the faster
engine in 68 of 72 (0.5.0: 59). The differential matrix and the Python suites run on pyarrow 26.0.0, and
`remainder`, new in Arrow v26, runs on the GPU.

- **pyarrow 26.0.0.** The differential matrix and the Python test suites run on pyarrow 26.0.0 (CI pin, venv).
  Four pyarrow bugs the matrix worked around on 25.0.1 are fixed in 26.0.0 (`utf8_normalize` composing for NFC
  and NFKC, by our apache/arrow#51237; `pairwise_diff`, the boolean fill-null kernels and `winsorize` on a
  sliced array honouring the offset): their pinning tests failed on 26.0.0 as designed and were retired with
  the workarounds, so the oracle is `pyarrow.compute` on the slice itself again. The `binary_slice`
  default-stop overflow remains (apache/arrow#51222), with its pinning test. Three more pinned behaviours
  changed in 26.0.0 and their tests say so now (`cumulative_max`'s default start, the out-of-range
  float-to-int cast, the fixed-size-list Parquet file pyarrow's reader used to reject), and the registry
  carries 26.0.0's five new function names: `remainder` runs on the GPU as `modulo()` has always computed it
  (the C `%`), `remainder_checked`, the floored `modulo` / `modulo_checked` and `search_sorted` are recorded
  as missing.
- **The group-count probe on keys that are not evenly frequent.** The group-count probe of the Polars engine
  and of `datafusion-arrowmetal` estimates with Chao1 for sampling without replacement (Chao and Lin 2012) and
  takes an estimate only when the sample before it confirms it; a range still unconfirmed at the largest
  sample reaches the Good-Turing bound. A group-by whose rows are concentrated on a few of its keys (the
  estimate at least 30 times the effective number of keys) is left to the CPU engine whatever its count: on
  such keys the GPU group-by measured slower than Polars in 69 of 72 cases
  (`Benchmarks/results/group_skew_2026-11-05.csv`). On Polars 1.44.1 the default picks the faster engine in 68
  of 72 skewed cases (was 59) and 72 of 72 with log-normal group sizes (was 65), and no longer runs the GPU
  where it is slower (was 13 cases, 0.42x to 0.93x); on 2.0.0, 0 such runs (was 5). Uniform keys get the same
  decisions, at 71 to 720 µs a probe. `Benchmarks/group_skew_bench.py` and the `gskew` family of
  `datafusion/examples/bench.rs` time it (docs/FINDINGS.md, Round 23).

## 0.5.0 — 2026-10-08

Everything below is new in 0.5.0. The Polars `MetalEngine` runs on polars 2.0.0 (IR (15, 2)) as on 1.44, and
the default policy loads one measured crossover table per Polars major: on 2.0.0, whose own group-bys,
joins and sorts run at 0.72x of 1.44.1's time at the median, the default takes 52 of 107 benchmarked
in-memory cases at 50,000,000 rows, every one 1.35x to 7.94x faster than the faster Polars 2.0.0 engine and
none behind (`Benchmarks/results/polars_engine_bench_2026-10-08-polars2-refit.csv`); on 1.44.1 the 0.4.0
table and its numbers stand. A `mean` over an integer column runs in one pass from the integer column in
the Polars and plan engines, with the same bits as before (two int32 keys, 200 groups: 20.7 to 14.3 ms at
50,000,000 rows on polars 2.0.0). The group-count estimate cache holds on polars 2.0.0. The pip extra
installs `polars>=1.44,<2.1`. The DuckDB extensions are built and tested against DuckDB 1.5.6.

- **The default's crossover table for polars 2.0.0.** `python/arrowmetal/_engine_crossovers_pl2.py`,
  fitted from a sweep on polars 2.0.0 (`Benchmarks/results/polars_engine_crossover_2026-10-08-polars2.csv`:
  250,000 to 50,000,000 rows in memory and the Parquet scan cases at 1,000,000 to 50,000,000 rows,
  one process per size, every one started at a 1-minute load below 3.5 on AC power; conditions in
  `polars_engine_crossover_2026-10-08-polars2_conditions.txt`) and the default benchmark
  (`polars_engine_default_groupby_raw_2026-10-08-polars2.csv`: 87 group-by, unique and sort cases at
  2,000,000 and 50,000,000 rows, and the sort, unique and 1,000- and 10,000-group cases at 5,000,000,
  10,000,000 and 20,000,000 rows). Polars 2.0.0 runs its group-bys, joins and sorts faster than 1.44.1
  (its own time is 0.72x of 1.44.1's at the median over the cases the 1.44 default takes, down to
  0.25x on `unique` over two keys), so on 2.0 the default leaves more to Polars: two-key and
  one-key `sum` and `mean` at 200 to 10,000 groups, the String-column sort (and `(p)` of the same
  class), the String-key join, semi join and top-k; the numeric sort crossover is 10,000,000 rows
  (1.44: 947,836), `unique` 2,943,034 (1.44: 5,494,090). Measured with the table in force
  (`polars_engine_bench_2026-10-08-polars2-refit.csv`, 50,000,000 rows, AC): the default takes 52 of
  107 in-memory cases, every one 1.35x to 7.94x faster than the faster Polars 2.0.0 engine, none
  behind; the 12 cases it stopped taking were 0.89x to 2.75x. `Benchmarks/polars_engine_crossover.py
  --check` regenerates both modules from their own inputs.
- **Group-count estimates cached on polars 2.0.0.** The engine keys its group-count estimate cache
  on the key columns' buffer addresses through `Series._get_buffer_info()`, which polars 2.0 removed;
  on 2.0 every probe sampled again. A single-chunk column is now named through the pointer the
  Series exposes (`PySeries.as_single_ptr()`), so the cache holds on 2.0 as on 1.44; a chunked or
  String column still gets no entry and is probed each time.
- **One crossover table per Polars major.** `MetalEngine()`'s default policy loads its crossover
  table by the running Polars' major (`_engine_policy.TABLES`, `table_for`), on its first decision
  rather than at import: Polars 1.x loads `_engine_crossovers.py`, the 1.44.1 table, unchanged;
  Polars 2.x loads `_engine_crossovers_pl2.py`, the module generated from the 2.0.0 sweep, or, in
  an install without it, the 1.44.1 table with a warning the first time. `compatibility()` gains
  `crossover_table` (the module, its `SOURCE` and the Polars version of its sweep), and
  `python -m arrowmetal.polars_engine check` prints it. `Benchmarks/polars_engine_crossover.py`
  gains `--out` (the module to write or check), writes a major's module only from a sweep run on
  that major, and `--check` checks every table module present. `test_engine_policy.py` runs the
  table tests and the `--check` test once per table module.
- **Integer means in the Polars and plan engines, one pass.** A `mean` over an integer column
  (Int8 to Int64, UInt8 to UInt64) is computed from the integer column itself by the group-by's
  integer mean kernel: the exact sum of each group divided by its count, rounded once. Before, the
  plan materialised the column cast to Float64 (400 MB at 50,000,000 rows) and averaged that. The
  answer is the same: the engine checks in one min/max pass that every value converts to Float64
  exactly (below 2^53) and that no group's sum can wrap 64 bits, and otherwise takes the Float64
  path as before (`Executor.integerMeanIfExact`, `test_integer_mean_matches_polars_for_ordinary_and_extreme_values`).
  On Polars 2.0.0 at 50,000,000 rows (`Benchmarks/results/polars_engine_bench_2026-10-07-polars2.csv`
  before, `polars_engine_bench_2026-10-08-polars2-after.csv` after, both on AC power with their
  conditions files): two int32 keys, mean of an int64 column, 200 groups 20.7 -> 14.3 ms, 1,000
  groups 20.9 -> 14.8 ms, 100,000 groups 28.2 -> 18.9 ms, 1,000,000 groups 36.6 -> 25.5 ms; one
  key, 100,000 groups 24.5 -> 16.7 ms. Over the 62 cases the default takes on 2.0.0: 0.86x to
  7.72x with four behind before, 0.89x to 7.88x with one behind after (the sort with a String
  column, 0.89x).
- **Polars 2.0.0 and the engine.** `MetalEngine` runs on polars 2.0.0 (IR (15, 2)) as on 1.44
  (IR (14, 7)). `TESTED_IR_VERSION` is now one version per IR major, `((14, 7), (15, 2))`, and
  `TESTED_POLARS` is `("1.44.1", "1.44.2", "2.0.0")`; an IR major outside these keeps every plan with
  Polars, and a newer minor of a tested major runs and warns once. `KNOWN_NODE_KINDS` keeps
  `ExtContext`, which polars 2.0.0 no longer has (2.0 removed `LazyFrame.with_context`).
  `compatibility()` gains `ir_tested`, and `python -m arrowmetal.polars_engine check` names the Polars
  the capability table was generated on when it differs. Polars 2.0 removed `LazyFrame.profile`;
  there `MetalEngine.profile` raises `NotImplementedError`. On polars 2.0.0 `test_polars_engine.py`,
  `test_polars.py` and `test_polars_sort_order.py` pass, with the `profile` tests and the
  capability-table comparison skipped (docs/ENGINE_CAPABILITIES.md is the 1.44.1 table;
  docs/ENGINE_CAPABILITIES_POLARS2.md is the same generator run on 2.0.0: the engine takes the same
  1,326 of 2,523 plans, and 63 plans Polars 1.44.1 accepted are rejected by Polars 2.0.0 itself). The
  in-memory engine of 2.0.0 lowers `x * -1.0` to a negation and `x / c` to a multiply by the
  reciprocal as 1.44.1 does; the streaming engine, the default of `collect()` on 2.0.0, evaluated
  frames of 2 and 9 rows element-wise on both versions, so `test_multiply_by_minus_one_is_a_negation_like_polars`
  compares with `engine="in-memory"`.
- **Polars bench: `keep="any"`.** `Benchmarks/polars_engine_bench.py` gains case (r2), `unique` over
  (region, sub) with `keep="any"`, beside (r) with `keep="first"`. A run of (r), (r2) and (m) at
  50,000,000 rows on 2026-10-04 (`Benchmarks/results/polars_engine_bench_2026-10-04.csv`, conditions in
  `bench_conditions_2026-10-04-polars.txt`): Polars in-memory 161.74 ms (keep first) and 150.31 ms (keep
  any) against `MetalEngine()` 15.71 and 15.72 ms, 10.3x and 9.6x; the sort 414.61 against 58.77 ms,
  7.06x. The README and docs/POLARS.md keep citing the 2026-10-02 run, the one every Polars figure
  comes from.
- **DuckDB 1.5.6.** Both DuckDB extensions are built and tested against DuckDB 1.5.6 (`source_id
  069cc9f9b5`), with no code change: `duckdb-extension/build.sh` fetches the v1.5.6 headers, and
  `build_rewrite.sh` builds the optimizer extension for the release of the installed `duckdb` module.
  On 1.5.6 the DuckDB tests pass as on 1.5.5 (`test_duckdb.py` and `test_duckdb_rewrite.py`, 252
  passed), and the conformance grid gives the same counts shape for shape: 33,376 queries, 21,844
  rewritten and identical, 11,532 left to DuckDB, 0 different
  (`Benchmarks/results/engine_conformance_2026-10-04.csv`). The rewrite benchmark rerun on 1.5.6 on
  AC power (`Benchmarks/results/duckdb_rewrite_2026-10-04-ac.csv`, conditions in
  `duckdb_rewrite_2026-10-04-ac_conditions.txt`) gives the same `auto` floors, and the floors now cite
  it: every query `auto` rewrites is 1.08x to 5.32x faster than DuckDB on the best run and 1.04x to
  4.54x on the median; DuckDB's own best times are 0.96 to 1.12 times those of the 1.5.5 run of
  2026-10-02. On the first run after 500 ms of idle, four of the thirteen rewritten pairs are behind
  DuckDB's, down to 0.38x. A run of the same day on battery power
  (`Benchmarks/results/duckdb_rewrite_2026-10-04.csv`) gives the same floors.

## 0.4.0 — 2026-10-02
`datafusion-arrowmetal` is 0.4.1 on crates.io, published the same day with no code change: docs.rs builds
its documentation on its default Linux target, where 0.4.0 had asked for `aarch64-apple-darwin` and could not
be built there. `datafusion-arrowmetal = "0.4.0"` in a Cargo.toml resolves to it.

Everything below is new in 0.4.0. `datafusion-arrowmetal`, on crates.io, is a physical optimizer rule
for Apache DataFusion 55.1: registered on a `SessionContext`, it runs full sorts of 250,000 rows and
more on the GPU, 6.9x to 28.8x faster than DataFusion alone up to 50,000,000 rows
(`datafusion/results/datafusion_sort_warm_2026-09-29.csv`), and the `count(*)`, `DISTINCT` and integer
`MIN`/`MAX` group-bys its measured table takes over `MemTable`s of 50,000,000 rows or more, 2.31x to
4.27x faster warm (`datafusion/results/datafusion_groupby_refit_check_2026-10-02.csv`,
`datafusion_groupby_default_import_2026-10-01.csv`); 13,632 query pairs run with and without the rule
give the same answers. The Polars `MetalEngine` passes every Polars sort key as one key with Polars'
null placement and float order, so a sort keeps Polars' key count and `sort().head()`, `top_k` and
`bottom_k` run as the GPU top-k (the top 100 by a nullable Float64 key descending over 50,000,000 rows,
`shapes="all"`: 129.53 → 11.07 ms, `Benchmarks/results/polars_engine_sort_options_2026-09-30.csv`); its
group-by crossovers are refitted and held to the default benchmark, where the default takes 54 of the
150 group-by case-size pairs, each 1.12x to 10.69x of the faster Polars engine on the best run
(`Benchmarks/results/polars_engine_default_groupby_2026-09-30.csv`); over the whole engine benchmark,
220 case-size pairs at 2,000,000 and 50,000,000 rows, the default takes 75, each 1.52x to 11.54x faster
than the faster Polars engine with none behind, and every result is equal to Polars'
(`Benchmarks/results/polars_engine_bench_2026-10-02.csv`); the conformance grid compares
15,376 cases with Polars, 0 unclassified. Every query the DuckDB rewrite's `auto` mode rewrites is 1.09x
to 5.03x faster than DuckDB on the best run (`Benchmarks/results/duckdb_rewrite_2026-10-02.csv`). A
column held as many Arrow arrays imports in one call with no concatenated copy (C, Swift, Python, Rust,
Go, Node, R), and sorts take a null placement and a float order per key (`ieee`, `total`,
`nan_largest`). Correctness: kernels over arrays near 2^32 elements, and row-wise grids of 2^32 threads,
no longer wrap and skip rows; Parquet's fixed-width decode no longer overwrites a column whose decoded
bytes pass 4 GB; `count(expr)` in a plan's `group_by` and the streaming group-by's `count(column)` count
the non-null values for every type; the streaming external sort merges NaN where the GPU sort placed it;
Node imports empty typed arrays and empty Arrow vectors. Behaviour changes: index arrays (argsort,
top-k, lexsort, the ranks, join indices, a group's representative rows) are UInt32, and rows past
2^32 - 1 are refused; a Float64 group `sum` is the correctly rounded sum of the group's values (equal
to `math.fsum`, independent of row order) and a Float64 group `mean` that sum divided by the count,
rounded once; the Polars engine's `sort_helper_keys` shape class is gone, and
`MetalEngine(shapes={"sort_helper_keys"})` raises `ValueError`.

- Behaviour change: index arrays are UInt32 (Arrow `uint32`); rows beyond 2^32 - 1 are refused.
  `argsort` (every sortable type), `topK`, `partitionNthIndices`, `lexsortIndices`, the hash join's
  index pairs, the ranks (`rowNumber`, `rank`, `denseRank`, `maxRank`, `rank(tiebreaker:)` and the
  engine's `row_number` / `rank` / `dense_rank` window columns), `GroupByKeys.representativeRows()` and
  `GroupByKeys.rowIndices` return UInt32 where they returned Int32, so a row number of 2^31 or more comes
  back as itself instead of negative. The width is unchanged; the type matches arrow-rs
  `sort_to_indices` and Polars' `IdxSize` (pyarrow returns uint64, with the same values). A call whose
  row numbers would pass 2^32 - 1 throws `"<op>: row N does not fit the UInt32 index type (row numbers
  go up to 4294967295)"`. `take` accepts Int32, Int64 and UInt32 indices as before; an Int64 index that
  the 32-bit gathers of nested, fixed-size-binary and interval columns, or `am_scatter`, would have
  narrowed onto another row is now an out-of-range error. Unchanged types: dictionary codes, `index_in`,
  group ids, `inverse_permutation` and `list_parent_indices()` (int32; `inverse_permutation` and
  `list_parent_indices()` now refuse more than 2^31 rows, whose positions do not fit, and
  `list_parent_indices64()` no longer goes through the int32 form; `dictionary_encode` and
  `run_end_encode` refuse codes or run ends past 2^31 - 1), `indices_nonzero` (uint64). C ABI:
  the same calls return format `I`. Python: `pa.uint32()`; `take` of a list builds int64 indices.
  Rust: `UInt32Array`. Go and Node: uint32 / `Uint32Array`. R: an integer vector when every value fits,
  a double vector otherwise, as `arrow` reads uint32. Tests: `IndexTypeTests` (7, one over 2^31 + 2^20
  rows with `ARROWMETAL_BIG_TESTS=1`), `test_index_type.py`, and the index cases of the differential
  harness compare values against pyarrow's uint64. Timed against the Int32 build, alternating, at
  10M and 50M rows (argsort of int64, float64 and utf8, top-k, partition_nth, lexsort, rank, group-by
  keys, take, join indices): none is more than 1% slower in both best and median time
  (`Benchmarks/results/index_type_2026-10-01.csv`); docs/DESIGN.md has the table.
- Kernels over arrays near 2^32 elements: 32-bit loop steps, block ends and byte positions that passed
  2^32 now stop at the end or are taken in 64 bits. Before, on 2^32 - 1 rows with no error: a group-by
  count missed the last block's 4,194,303 rows, the group order 2,097,151, the sort's digit histogram
  33,554,431; `and`, `or`, `xor` and `not` of boolean columns and a filter's block scan did no work (the
  word count `(n + 31) / 32` was 0); the fused expression reduce counted 0 rows; and the whole-column
  aggregates (`sum`, `min`, `max`, `product`, `min_max`, `variance`, `skew`, decimal `sum`), the
  partition's select and the utf8_view byte total ran grid-stride loops that do not end once `n` is
  within 2^19 of 2^32 (2^21 for the four-wide `sum`, `min` and `max`, 2^18 for the last two). Parquet's fixed-width decode wrote rows over the start of
  a column whose decoded bytes passed 4 GB (a dictionary-encoded Int64 column of 541,065,216 rows, an
  INT96 column of 358,962,517). Below those sizes every kernel visits the same elements in the same
  order, so results are unchanged. Block loops walk by offset and grid-stride loops keep the plain step
  wherever it cannot wrap: one call per kernel family at 10M and 50M rows, alternated against the build
  before, has none slower in both best and median time by more than 1%
  (`Benchmarks/results/index_wrap_2026-10-01.csv`). Tests: `IndexWrapTests` (8, each over 2^32 - 1 rows with
  `ARROWMETAL_BIG_TESTS=1`, on periodic columns mapped back to back so a 32 GiB column needs 1 GiB of
  memory) and `test_parquet_4gb_columns.py` (3); `Benchmarks/results/index_wrap_limit_2026-10-01.txt`.
  docs/FINDINGS.md round 18.
- C header: the `am_query` grammar comment lists `signbit` and `is_nan` among the unary operators.

- Fused expressions: `(signbit x)` and `(is_nan x)`, boolean, null where `x` is null. `signbit` is true
  for -0.0, negative values, -inf and a NaN with the sign bit set (any payload); on a signed integer it
  is `x < 0`, on an unsigned one false. `is_nan` is Arrow's. With them a float column compared with a
  literal in IEEE 754 totalOrder (arrow-rs: -NaN below -inf, +NaN above +inf, -0.0 below +0.0;
  DataFusion 55.1 rewrites -0.0 to +0.0 before comparing) is one fused expression; docs/EXPR.md has the expression for every operator against a finite,
  zero or infinite literal. Swift `Expr.signBit` / `Expr.isNaN`, Python `Expr.signbit()` /
  `Expr.is_nan()`, the plan JSON and `am_query` text take the same names. A NaN literal now prints with
  its sign (`(f64 -nan)`), so +NaN and -NaN literals no longer share a compiled kernel. Tests:
  `ExprSignBitTests` (7) and `test_expr.py` (9 new cases) against the totalOrder keys of Float32 and
  Float64 columns holding ±0.0, ±inf, subnormals, NaN of both signs with four payloads each, and nulls.
- Row-wise kernels over 2^32 - 255 to 2^32 - 1 elements: their grid of 2^24 threadgroups is 2^32
  threads, which the GPU wraps, and the kernel ran no thread (a `bitwise xor` over 2^32 - 1 UInt8
  values got 0 bytes right, with no error). Such a grid is now folded into rows of 65,536 threadgroups,
  as the per-group grids already were, and every kernel reads its position through the fold; the
  two-level scans (string, join, unique, cumulative, forward-fill and window offsets) fold the same way.
  A grid past 2^32 threads, which a 32-bit index cannot address, stops with a message instead of
  running wrapped. The fused group-by kernels' last chunk near 2^32 rows no longer wraps its end. No
  measurable cost: 0.957x-1.006x best time on add, bitwise_and, abs and a fused group-by at 10M and
  50M rows (`Benchmarks/results/grid_fold_2026-10-01.csv`). Tests: `GridRowFoldTests` (5), and the
  whole Swift suite run with the fold forced on. docs/FINDINGS.md round 17.

- Sort key options: a third float order, `nan_largest` (Polars' and NumPy's): every NaN one value above
  +inf in both directions, last ascending and first among the values descending, -0.0 tied with
  +0.0. Like `total` it is one key map in front of the same radix passes (`ieee`'s map with the
  descending key the plain complement), and a single-key sort + limit stays a GPU top-k with it,
  nulls first or last. Swift `FloatOrder.nanLargest`, C ABI `float_order` 2 (`am_argsort_ex2`,
  `am_sort_ex2`, `am_top_k_ex`, `am_lexsort_ex2`), plan JSON `"float_order": "nan_largest"`, Python
  `float_order="nan_largest"`, Rust `FloatOrder::NanLargest`, Go `FloatNanLargest` (on
  `ArgsortWith`, `SortWith`, `TopKWith`, `LexsortWith`), Node `floatOrder: 'nan_largest'` (on
  `argsort`, `sort`, `topK`, `lexsort`), R `float_order = "nan_largest"` (on `am_argsort()`,
  `am_sort()`, `am_top_k()`, `am_lexsort()`).
  - Window `order_by` keys take the sort key options: each key's null placement and float order, in
    the plan JSON (`[column, descending, {"nulls", "float_order"}]` or the key object, with a window
    spec's own `nulls` / `float_order` as the defaults) and in Python (`with_rank(...,
    null_placement=, float_order=)` and the other window methods). Tie groups follow the order: under
    `total` a Float key ties on identical bits only. Keys that name no option rank exactly as before.
  - The streaming external sort takes them too: `ExternalSortOperator.Key(_:descending:nullsFirst:
    floatOrder:)`, `am_stream_sort_ex` (per key `null_placement` and `float_order`), and
    `Stream.sort(..., null_placement=, float_order=)` / `sort_to_ipc`. The per-batch GPU sort and the
    CPU k-way merge order by the same rules, so a NaN now merges where the batch sort put it (the merge
    used to compare NaN as neither less nor greater); a Float32 key reaches the merge with its NaN bits
    as they are, so under `total` a signaling NaN keeps its place among the NaNs (widening it to a
    Double quieted it, and the merge put it after the quiet NaNs; `StreamSortFloat32Tests`). With a limit, the top-n threshold keeps the rows
    that can still win under the key's options (a batch holding nulls when they sort first, NaN rows
    where the float order puts NaN ahead), and a NaN threshold no longer rejects the later rows.
  - Tests: `SortNanLargestTests` (argsort, sorted values, both top-k selections and lexsort under
    `nan_largest` at sizes around the radix block and past the 2^18 analysis threshold, the plan JSON
    and its top-k fusion, window row numbers and ranks for all three float orders and both null
    placements, the external sort with and without a limit, against a CPU reference);
    `test_sort_nan_largest.py` (the same against Polars' own `sort(maintain_order=True)`, pyarrow and
    the totalOrder definition).
  - Go and Node tests: every direction × null placement × float order against a stable reference
    of the documented order on Float64 and Float32 columns holding NaN of both signs, ±0.0, ±inf and
    nulls (argsort index for index, sort bit for bit, top-k as the head of the argsort, lexsort per
    key), a hand-picked column with its expected indices, and the plan JSON `"float_order":
    "nan_largest"` in each key form and as the sort-level default, with and without a limit.
- Node: `MetalArray.fromTypedArray` of an empty typed array (`new Float64Array(0)` and every other
  typed-array type) failed with "values buffer is null", and so did `fromArrow` of an Arrow JS
  `makeData({ type, length: 0 })` (any type; for utf8 an empty offsets buffer was refused). A
  zero-length `ArrayBuffer` has no backing store, so the view's base address is null; a buffer that
  holds no bytes now points at a zero-filled region instead (an empty validity bitmap is the absent
  one), and a zero-row utf8 array's offsets buffer may be empty. `test/empty.test.js` covers empty
  input through `fromTypedArray` (every type, with and without a validity bitmap, zero-length views),
  `fromArrow`, `fromChunks` (empty chunks alone and next to non-empty ones, a table with no batches)
  and back out through `toArrow` / `toTypedArray`. Go's `Import` of zero-length arrays already
  worked (arrow-go exports a non-null placeholder buffer); `TestImportEmpty` now pins it for 12
  types, built with no rows, all-null, and as zero-length slices, through `Import`, `ImportChunks`
  and `Export`.
- Polars `MetalEngine`: every Polars sort key is one ArrowMetal sort key, with Polars' order as the
  key's options — `"nulls": "first"` where Polars puts the nulls first (its default, in either
  direction), `"float_order": "nan_largest"` on a Float32 / Float64 key. The validity key a
  nulls-first nullable key used to add and the NaN key a descending float key used to add are gone,
  so a sort keeps the key count Polars gave it, a single-key `sort().head()`, `top_k` or `bottom_k`
  runs as the GPU top-k, and a nullable temporal key sorted nulls first is taken over a join, a
  group-by or a Parquet file as well (it used to need a validity column added to its in-memory
  scan). The `sort_helper_keys` shape class is gone with them (those sorts are `sort`), and
  `MetalEngine(shapes={"sort_helper_keys"})` raises `ValueError` as an unknown shape class name.
  `test_polars_sort_order.py` pins Polars' ordering rules on the installed Polars (they hold for
  1.44.1 and 2.0.0rc2) and checks each dtype, direction, null placement and multi-key sort for one
  plan key per Polars key.
  - Measured on an M4 Max, the build before this change and this one alternating, three rounds, best of
    5 after a 100 ms warm-up each (`Benchmarks/results/polars_engine_sort_options_2026-09-30.csv`),
    `shapes="all"` cold, best / median: top 100 by a nullable Float64 key descending (x4), 50M rows
    129.53 / 129.89 → 11.07 / 11.09 ms (warm 122.91 → 4.85 ms), 2M rows 12.31 → 2.57 ms; top 100 by a
    Float64 key descending (n), 50M 79.93 → 11.50 ms, 2M 8.56 → 2.17 ms; sort by a nullable Float64
    key descending (x2), 50M 133.85 → 93.02 ms (the default: 134.03 → 93.54 ms), 2M under the default
    15.71 → 8.79 ms; filter, then sort by (int32 asc, nullable Float64 desc) with a String column (p),
    50M 349.44 → 321.81 ms (the default 350.54 → 317.39 ms), 2M 25.82 → 16.01 ms. The sorts with no
    option to change, the top-k by an int64 key and the group-by controls are unchanged: the rows
    more than 5% slower in best and median over the three rounds were timed again alone, eight
    alternating rounds of 100 runs, at 0.95 to 1.25 (before ÷ after) in best and 0.96 to 1.22 in
    median.
  - The sort and top-k cases were swept again for the default's crossovers
    (`Benchmarks/results/polars_engine_crossover_2026-09-29-sort.csv`): `sort` over in-memory frames
    is taken from 1,000,000 rows (the sort kernels' crossover; it was 1,026,501, and 1,000,000 for the
    sorts that had helper keys), and with a String column from the 5,000,000-row floor (it was
    6,301,531). `top_k` is still not taken: (n) is fitted at 6,600,767 rows (1.81x the faster Polars
    engine at 50M), but (x4), whose top 100 are null rows, is at 0.75x to 1.05x.
- Engine conformance grid (Polars): seven more sort shapes — stable sorts with nulls first and last,
  three keys with per-key null placement, ties falling through to the next key, `top_k`, `bottom_k`
  and a two-key top-k — over every dtype. Recorded run
  (`Benchmarks/results/engine_conformance_2026-10-02.csv`, the per-shape table and the largest
  differences in `engine_conformance_2026-10-02_report.txt`): 15,376 cases, 15,096 pass, 33
  documented (float summation order; one of them an int64 group mean over the integer extremes,
  where the correctly rounded group mean and Polars' differ by 8.76e-8 u sum(|x|), as much as the
  answer itself), 0 unclassified, 247 where Polars' plan has nothing to run.
  `docs/ENGINE_CAPABILITIES.md`: the Parquet sort by a nullable temporal column runs on Metal for
  every temporal type.
- Grouped Float64 `sum` and `mean` are correctly rounded, and are computed without putting the rows
  in group order. **Behaviour change:** a Float64 group `sum` is now the binary64 value nearest the
  exact sum of the group's non-null values (ties to even), equal to `math.fsum` of those values; it
  no longer depends on row order, and it differs in the last bits from the earlier ordered sum in
  some groups (it is never further from the exact sum). A Float64 group `mean` is the exact sum
  divided by the count, rounded once. Special values: a group holding NaN returns NaN (the canonical
  quiet NaN `0x7FF8000000000000` when every NaN in it is that one, else the group's first NaN in row
  order, quieted); +inf together with -inf returns the canonical quiet NaN; otherwise an infinity is
  returned as is; a sum whose exact value is finite is returned even where a running sum would
  overflow (`[max, max, -max]` gives `max`), and one whose exact value is beyond the largest double
  rounds to ±inf; an exact zero is -0.0 only when every value of the group is -0.0. `am.group_by(...)`,
  the plan runner, the C ABI and the bindings over them return these; the streaming group-by keeps
  its ordered sum. Float64 `min` and `max` return the same bits as before.
  - How: two passes over the rows in place. The first takes each group's largest exponent and its
    count and notes NaN, ±inf and +0.0; the second adds each value, as an integer in a fixed-point
    window below that exponent, to a 128-bit accumulator with 32-bit atomics that carry word by word.
    One rounding per group finishes it. A group whose rounding the window cannot settle, or that holds
    a NaN other than the canonical one, is summed exactly on the host from its own rows. Grouped
    `min` and `max` keep a group's four table words in one 16-byte entry, issue an atomic only when a
    row improves on what it read, and keep no count. A `sum` and a `mean`, or a `min` and a `max`, of
    one column on one grouping share one call.
  - Measured on an M4 Max, the builds before and after timed alternately in three rounds
    (`Benchmarks/results/groupby_float64_2026-09-30.csv`, `Benchmarks/groupby_float64_bench.py`): at
    50M rows over one or two int32 keys, with and without 10% nulls, 200 to 25M groups, `sum` and
    `mean` are 1.41x-2.66x faster through `am.group_by(keys)` and 1.34x-2.33x through the plan
    runner (one key, 1M groups: 43.50 → 17.69 ms and 47.75 → 22.11 ms; 25M groups: 283.67 → 197.05 ms
    and 328.73 → 242.34 ms); `min` + `max` in one plan 1.29x-2.12x (1M groups: 28.86 → 13.63 ms);
    `min` or `max` alone 0.95x-1.51x. `count`, an Int64 `sum` and a Float32 `sum` in the same runs:
    0.96x-1.04x. The kernels alone at 50M rows
    (`Benchmarks/results/groupby_float64_profile_2026-09-30.csv`): `sum` 10.62 → 3.48 ms at 200
    groups, 39.78 → 14.17 ms at 1M and 227.11 → 110.43 ms at 25M; `min` + `max` 10.64 → 5.91 ms at
    1M and 82.82 → 35.65 ms at 25M. Polars `MetalEngine()` at 50M rows
    (`Benchmarks/results/polars_engine_groupby_float64_2026-09-30.csv`): the grid's `min` + `max` cases (over an int64 column)
    the default runs on the GPU 1.19x-2.59x faster (1M groups: 48.36 → 18.67 ms), `(l)` Float64 `sum` + `mean` 46.12 →
    29.68 ms. Through the DataFusion rule forced on at 50M rows
    (`datafusion/results/datafusion_float64_groupby_2026-09-30.csv`): Float64 `sum` and `avg`
    1.33x-1.82x faster than before and 0.59x-2.55x of DataFusion alone; `MIN` + `MAX` 1.06x-1.19x
    faster and 0.31x-1.03x of DataFusion alone.
  - Through the DataFusion rule, a Float64 `MIN`/`MAX` runs on the plan runner's own `min` + `max`
    (7.34 ms at 200 groups from 50M rows, `Benchmarks/results/groupby_float64_2026-09-30.csv`); only
    a column holding a NaN or both zero signs keeps the four helper aggregates per extreme (36.88 ms
    there, `datafusion/results/datafusion_float64_groupby_2026-09-30.csv`), as the
    `datafusion-arrowmetal` entry states. To improve: at 25M groups from 50M rows, the grouping itself
    (`am.group_by(keys)` with a `count`) is 110.12 ms of the 197.05 ms `sum`
    (`groupby_float64_2026-09-30.csv`).
  - Tests: `GroupSumExactTests` (Swift) and `python/tests/test_group_sum_exact.py` against
    correctly rounded references (special values, signed zeros, subnormals, overflow, ties,
    cancellation, 2^24 + 3 groups, min/max with NaN and both zeros), and the differential rows
    `group_by_sum_correctly_rounded` and `group_by_mean_correctly_rounded`, bit for bit against the
    exact value rounded once.

- Polars `MetalEngine()`: the group-by crossovers refitted after the grouped Float64 sum and mean and
  the grouped min/max were rebuilt. The group-by cases that run them ((c), (l), (t3), (t4), (t6), (t7),
  (v3), (v4) and the grid's mean and min + max cases; an int64 mean runs as a Float64 mean) were swept
  again at the eight sizes, and the grid gained a Float64 sum over each key set and group count,
  `(g1fsum200)` to `(g2fsumR2)` (`Benchmarks/results/polars_engine_crossover_2026-09-30-groupby.csv`;
  the table is regenerated from it with the margins, String floor, untaken rows/2 bucket and 1.5x
  headroom unchanged), then held to the default benchmark (below): `Benchmarks/polars_engine_crossover.py
  --bench` takes a class or group-count bucket only from the smallest benchmarked size above the
  largest size at which a case of it the default took was behind the faster Polars engine on the best
  run or the median (`BENCH_RATIO` 1.0; a case of several classes counts against the ones whose own
  one-class cases there are not all ahead; the table records each benchmarked row as `benchmark`).
  Buckets taken lower: one-key mean at 10,000 and 100,000 groups from 2,436,520 and 2,524,249 rows
  (were 4,172,575 and 16,235,764) and at 1,000,000 from 7,500,000 (was not taken); one-key min + max
  at 100,000 groups from 2,184,147 (was 2,961,043) and at 200 and 1,000 groups from 19,740,807 and
  19,709,259 (were not taken); two-key mean at 200 groups from 9,923,043 (was not taken), at 1,000
  from 9,720,262 (was 17,349,489) and at 1,000,000 from 7,500,000 (was 7,885,821); two-key min + max at
  10,000 and 100,000 groups from 1,171,750 and 802,938 (were 2,365,095 and 2,029,638). Raised: one-key sum at 10,000 groups 3,987,931 →
  6,041,361 and two-key sum at 1,000 groups 6,201,868 → 11,993,616 and at 10,000 2,453,179 →
  2,777,623 (the new Float64 sums); one-key min + max at 10,000 groups 2,583,360 → 2,995,140; two-key
  min + max at 200 and 1,000 groups 6,185,532 → 10,534,566 and 5,836,081 → 8,162,302; by the default
  benchmark, two-key mean at 10,000 and 100,000 groups 1,790,854 and 3,902,244 → 50,000,000. With no
  group-count estimate,
  `group_by_multi:minmax`, `group_by:minmax` and `group_by_multi:mean` are taken from 11,675,406,
  19,740,807 and 24,143,946 rows (were not taken).
  - Measured (`Benchmarks/results/polars_engine_default_groupby_2026-09-30.csv`, the 75 group-by cases
    at 2M and 50M rows, the table before the re-sweep and the re-swept table before the benchmark
    rule, the same build, three alternating rounds, best of 5 after a 100 ms warm-up, the first run
    after 500 ms of idle recorded on its own): newly taken, against the faster Polars engine on the
    best run, at 50M `(g1mean1M)` 58.08 → 31.13 ms (1.87x), `(g2mean200)` 39.25 → 19.31 ms (2.03x),
    `(g1minmax200)` 1.34x, `(t4)` 1.30x, `(g1minmax1k)` 1.24x (1.01x on the median), at 2M
    `(g2minmax10k)` 1.18x and `(g2minmax100k)` 1.12x. The table in force takes 54 of the 150
    case-size pairs (was 48), every one at 1.0x or more of the faster Polars engine on the best run
    and the median there (1.24x to 10.69x at 50M, 1.12x to 1.63x at 2M).
  - To improve: at 2M rows the two-key means `(c)` (0.82x), `(g2mean100k)` (0.65x) and `(g2mean10k)`
    (0.87x, taken by the earlier table at 0.73x) are behind in that benchmark and the rule leaves them
    to Polars' in-memory plan; re-timed, three alternating rounds
    (`Benchmarks/results/polars_engine_default_groupby_retime_2026-10-01.csv`): 8.28 → 6.83, 8.24 →
    7.39 and 6.54 → 6.78 ms best against the faster Polars engine's 5.49, 5.61 and 4.98 ms, at 77 to
    90 CPU-ms instead of 4 to 6; `(g2minmax10k)`, in `(c)`'s 10,000-group min + max bucket, stays on
    the GPU (4.04 ms, 1.34x). Run back to back with no idle gap
    (`Benchmarks/results/polars_engine_groupby_backtoback_2026-10-01.csv`) the default runs the three
    means in 2.89, 3.03 and 2.41 ms against Polars' streaming engine's 5.48, 5.74 and 5.09 ms.
  - `Benchmarks/polars_engine_bench.py --idle` warms each call up again after the run it times after
    the idle gap, so the timed runs do not start in the state the gap left.

- `datafusion-arrowmetal` (`datafusion/`, docs/DATAFUSION.md): a physical optimizer rule for Apache
  DataFusion 55.1. Registered on a `SessionContext` (`session_context`, `with_arrowmetal` or
  `physical_optimizer_rules`), it replaces a full `ORDER BY` whose input has an exact row count of at
  least 250,000 with `MetalExec`, which collects the input, sorts it on the GPU through the plan runner
  with DataFusion's null placement and float order (IEEE 754 totalOrder), and returns DataFusion's
  batches. A `GROUP BY` or `DISTINCT` is replaced when a measured table (`datafusion/src/agg_table.rs`,
  generated by `datafusion/scripts/groupby_table.py` from the sweep and the default-check CSVs in
  `datafusion/results/`) takes its shape at the input's row count; when it runs, it estimates its
  number of groups from a sample of the keys and runs on the GPU where the table takes that number,
  handing the node back to DataFusion's own operators otherwise. The table takes ten series of three
  shapes over integer keys of a `MemTable` of at least 50,000,000 rows: `count(*)` over two int32
  keys at 31,623 to 3,162,277 groups; `DISTINCT` over two int32 keys at 1 to 1,414 and at 31,623 to
  3,162,277 groups; `MIN`/`MAX` of an integer column over two int32 keys or two keys with an int64 at
  31,623 to 3,162,277 groups, and over one int64 key at 316,228 to 3,162,277 groups
  (`datafusion/results/datafusion_groupby_sweep_2026-10-01.csv`: the float `MIN`/`MAX` family,
  Float64 and Float32, swept again after it moved to the plan runner's own min/max; the Float64
  `sum`/`avg` and integer `MIN`/`MAX` families from the 2026-09-30 sweep). `count(*)` over two int32
  keys is taken from 50M rows: at 10M its first run after 5 s of idle was 0.81x and 0.88x of
  DataFusion alone's first run after the same idle on two of its four cases
  (`datafusion/results/datafusion_groupby_default_import_2026-10-01.csv`). No float `MIN`/`MAX`
  series is taken: four are at least 1.65x faster warm from 5M or 10M rows, and at 50M rows two have
  a first run after 5 s of idle below DataFusion alone's (0.98x and 0.96x, Float32) and two a
  hand-back of the shape below 0.97x on the median run (0.952x and 0.951x;
  `datafusion/results/datafusion_groupby_float_minmax_check_2026-10-01.csv`).
  A series is taken where the GPU was at least 1.65x faster warm in its worst case, its first run
  after 500 ms and after 5 s of idle each at least as fast as DataFusion alone's first run after the
  same idle, and every hand-back of its shape at 0.97x or better. Top-k and filters are translated too and switched off by default. Hash joins (inner, left and right on
  equal int32, int64 or Utf8 keys, nulls matching nothing) are translated and decided by a measured
  join table (`datafusion/src/join_table.rs`, generated by `datafusion/scripts/join_table.py` from
  `datafusion/results/datafusion_join_2026-10-01.csv`), which takes none of its 18 cells, so the
  default replaces no join. Every node the rule looks at is reported with the reason it was taken or left, and every
  aggregate's run-time choice with its estimate; an ArrowMetal error, a panic in the GPU path or a
  refused memory reservation runs the replaced DataFusion subtree instead. A `GROUP BY` whose output
  carries an ordering (its input sorted on the keys) is left to DataFusion, whose plan relies on that
  order; a replaced join's result and its memory reservation are released once every output
  partition has taken its share.
  - Correctness: `tests/grid.rs` runs 13,632 query pairs with and without the rule (sorts with every
    null placement and direction, floats with ±0.0, ±inf, NaN, -NaN and NaN payloads, strings as
    Utf8, Utf8View and LargeUtf8, nulls, one and several partitions; every `GROUP BY` forced onto the
    GPU, forced back and with the measured choice; float `MIN`/`MAX` over groups of only infinities
    or one zero sign; every float comparison operator against ±0.0, ±inf and finite literals over
    columns with NaNs of both signs; 26 joins with repeated and null keys and an empty side): 0
    mismatches.
  - Float `MIN` and `MAX` run as the plan runner's own grouped `min`/`max` when the value column
    holds no NaN and at most one zero sign (read once on the CPU before the GPU call), with
    DataFusion's answer for a group of only -inf (`MAX`: the lowest finite value) or only +inf
    (`MIN`: the largest) and for the sign of a zero; Float32 `MIN`/`MAX` are taken too. A column
    with a NaN or both zero signs keeps the per-group counts and the hand-back of an order-dependent
    group. With the rule forced on (`datafusion/results/datafusion_minmax_2026-10-01.csv`, one and
    two int32 keys, 200 groups to rows / 2, 10M and 50M rows, both layouts, alternating with the
    crate before): 1.95x to 3.53x faster than before on the best run (two keys, 1,000,000 groups,
    50M rows: 101.26 → 30.72 ms, DataFusion alone 96.12 ms); against DataFusion alone 0.70x to 3.26x
    over Float64 and 0.44x to 2.49x over Float32.
  - A node's columns are imported at the same time, one thread per column, from 1,000,000 input
    rows (`datafusion/results/datafusion_sort_import_2026-10-01.csv`): full sorts 1.008x to 1.060x
    faster than before at 10M rows and 1.017x to 1.046x at 50M (int64 at 50M with 8,192-row
    batches: import 9.85 → 8.07 ms), top-k 1.045x to 1.166x; process CPU of a full sort at 10M
    rows 1.14x to 1.49x of before, at 50M 0.92x to 1.07x. The default's GPU aggregates
    (`datafusion/results/datafusion_groupby_default_import_2026-10-01.csv`) are at 0.942x to
    1.139x of before on the best run and 0.976x to 1.320x on the median of the rounds.
  - Joins with the rule (`datafusion_join_2026-10-01.csv`, probe tables of 10M and 50M rows, build
    tables of 10,000 to 10,000,000 rows): on int32 and int64 keys 1.16x to 2.29x faster than
    DataFusion alone warm with a count and a sum above the join and 1.03x to 1.64x with a `GROUP BY`
    above it, and in every integer cell some first run after 500 ms or 5 s of idle below DataFusion
    alone's first run after the same idle (lowest 0.47x); on Utf8 keys 0.22x to 1.60x.
  - Float comparisons in a filter: a column against a non-NaN literal (finite, zero or infinite,
    either side) is one fused expression with `signbit` and `is_nan`, in DataFusion 55.1's order
    (IEEE 754 totalOrder with -0.0 equal to +0.0); the hand-back of a column holding a NaN with the
    sign bit set and the refusal of zero and infinite literals are gone. Filters stay off by
    default: 0.31x to 0.79x of DataFusion alone
    (`datafusion/results/datafusion_filter_2026-10-01.csv`).
  - The aggregate sweep of `examples/bench.rs` (`--families gsweep`) also times `min`/`max` over a
    Float32 column.
  - Measured on an M4 Max, DataFusion's defaults (16 partitions), with a warm-up before timing,
    best of 5 (`datafusion/results/datafusion_sort_warm_2026-09-29.csv`): full sorts by an int64,
    Float64, Float32 or string key are 6.9x to 28.8x faster than DataFusion alone from 250,000 to
    50M rows (int64 at 50M: 1,581.22 → 69.74 ms, 6,104.1 → 125.8 CPU-ms). Over DataFusion's Parquet
    reader, 10.8x to 16.5x at 10M and 50M rows (`datafusion/results/datafusion_rule_2026-09-29.csv`).
    A sort over a Parquet file with a string column (read as Utf8View): 3.6x to 5.5x at 1M to 50M
    rows (`datafusion/results/datafusion_parquet_string_sort_2026-09-29.csv`). The aggregates the
    default runs on the GPU (20 cases at 50M rows, both table layouts, the latest measurement of each:
    `datafusion/results/datafusion_groupby_default_import_2026-10-01.csv` and
    `datafusion/results/datafusion_groupby_refit_check_2026-10-02.csv`) are 2.31x to 4.27x faster
    than DataFusion alone warm (`count(*)`, 1,000,000 groups, one batch per partition: 75.36 → 17.63
    ms, 1,128 → 62 CPU-ms); on the first run after idle, 1.24x to 2.17x faster than DataFusion alone's
    first run after the same 500 ms and 1.11x to 1.68x after the same 5 s, and 0.89x to 1.78x
    (500 ms) and 0.69x to 1.35x (5 s) of DataFusion alone's warm time. Measured twice, the same case's 500 ms idle-against-idle ratio
    differed by 0.65x to 1.80x. The same shapes handed back at run time are at 0.980x to 1.030x of DataFusion
    alone on the best run and 0.971x to 1.081x on the median. The first GPU
    query of a process compiles its Metal pipelines, 42 to 66 ms at 10M rows
    (`datafusion/results/datafusion_coldstart_2026-09-29.csv`). With the rule switched on for them
    (DataFusion alone ÷ with the rule): top-k 0.14x to 0.41x from 250,000 to 50M rows, filters 0.31x
    to 0.79x over `MemTable`s and 0.51x to 0.55x over Parquet, Float64 `sum`/`avg` 0.21x to 2.81x, Float64 `min`/`max` 0.33x to 3.41x and Float32
    `min`/`max` 0.29x to 2.63x at 1M to 50M rows, and about rows / 2 groups 0.44x to 1.11x at 50M
    rows; of the 38 aggregate series at least 1.65x faster warm at two sizes, 23 are left by their
    first run after idle at 50M rows (7 at 0.80x to 0.98x of DataFusion alone's first run after the
    same idle, 16 not measured after 5 s of idle there) and 5 by a hand-back of the same shape at 50M
    rows below 0.97x on the best or the median run (integer `MIN`/`MAX` over one int32 key, Float64
    `sum`/`avg` over two int32 keys and over two keys with an int64, float `MIN`/`MAX` over one int64
    key and over two int32 keys; lowest 0.925x).

- Go, Node and R: the per-key sort options and the chunked import.
  - Go (`go/arrowmetal`): `SortOptions{Descending, Nulls, FloatOrder}` (`NullsLast` / `NullsFirst`,
    `FloatIEEE` / `FloatTotal`) on `(*Array).ArgsortWith`, `SortWith`, `TopKWith` and
    `LexsortWith(columns, []SortOptions)`, and `(*Array).TopK`; `ImportChunks([]arrow.Array)`,
    `ImportChunked(*arrow.Chunked)`, `ImportColumn([]arrow.RecordBatch, i)`,
    `NewSourceFromBatches` and `ChunksSupported`, with no `array.Concatenate` for the types the
    chunked import takes. Each chunk's buffers are pinned for the call and each export is handed to C
    once.
  - Node: `argsort`, `sort` and `topK` take `{ descending | largest, nulls: 'last' | 'first',
    floatOrder: 'ieee' | 'total' }` as well as the boolean they took, and `lexsort` takes one
    `SortOptions` per key; `MetalArray.fromChunks` imports `Data` chunks or `Vector`s of one type as
    one array, and `fromArrow` of a `Vector` with more than one chunk, which was refused, now imports
    through it.
  - R: `null_placement` (`"at_end"` / `"at_start"`) and `float_order` (`"ieee"` / `"total"`) on
    `am_argsort()` and `am_sort()`, and `am_top_k()` and `am_lexsort()` with the same arguments;
    `am_array_chunks()` imports a ChunkedArray or a list of Arrays, reading the chunks in C from one
    `ArrowArrayStream`, so the R side does the same work for 10 chunks as for 1,000. `am_array()` of a
    ChunkedArray still concatenates first.
  - With the default options every existing call runs the entry point it ran before. The six new
    entry points are resolved when the library has them: an older `libArrowMetalC.dylib` still loads,
    and a new call names the entry point it lacks.
  - Tests: Go 66 test functions and 3 examples (20 functions and 2 examples new), 584 results with
    subtests, plain, under `-race` and under `GOEXPERIMENT=cgocheck2`; Node 84 tests (22 new); R 89
    `test_that()` blocks as testthat runs them (20 new), 920 expectations. The sorts are checked index
    for index against arrow-go's `SortIndices` and arrow R's `array_sort_indices` for the IEEE order
    with nulls last, and against a stable reference of the documented order for every direction,
    null placement and float order, on columns holding NaN of both signs and several payloads, ±0.0,
    ±inf and subnormals; `top-k` against the head of the argsort; the chunked import against the
    import of the concatenation over empty, one-row, sliced, all-null and no-null chunks.
  - Measured on an M4 Max (`Benchmarks/results/bindings_chunked_import_2026-09-29.csv`, three rounds,
    best): the chunked import against concatenating first and importing, int64 at 50M rows in 763
    chunks, Go 8.22 → 2.55 ms, Node 7.49 → 2.65 ms, R 7.74 → 3.37 ms with `gc()` between calls; float64
    with 10% nulls at 50M rows in 50 chunks, Go 8.14 → 2.78 ms, Node 80.17 → 2.58 ms (the JS
    concatenation assembles the validity bitmap), R 6.02 → 3.07 ms. At 10M rows the chunked import is
    3.0x to 3.5x faster in Go, 2.7x to 22.2x in Node and 1.3x to 1.5x in R (with `gc()`). The chunked
    import uses more CPU time per call (int64, 50M rows, 763 chunks: Go 14.5 → 31.2 CPU-ms). In R,
    with handles left to the collector, it is at 0.97x to 1.93x the time of the concatenation at 10M
    rows (docs/R.md, To improve).
  - The existing calls, previous commit against this one, four alternating rounds, best
    (`Benchmarks/results/bindings_call_overhead_2026-09-29_summary.csv`): at 10M rows every sort,
    argsort and lexsort in the three bindings is within 0.96x to 1.15x in best and 0.96x to 1.18x in
    median, and no import row (0.008 to 4.15 ms) is slower in both by more than 5% (15% under 1 ms).
    The three rows at 1,000 and 1,000,000 rows that were (Go `Argsort(true)` at 1,000 rows, `Lexsort`
    at 1,000 and 1,000,000) were timed again alone, eight rounds of 100 calls: 0.97x to 1.02x in best
    and 1.02x to 1.14x in median.
  - Node `fromArrow` of an int64 vector, a few microseconds per call, timed again alone: 1.83x the
    CPU time at 10M rows in eight rounds of 100 calls (0.016 → 0.029 ms) and 0.72x in two rounds of
    1,000 calls; 2.7x in best at 1,000 rows in the rounds of 1,000 calls (0.0012 → 0.0032 ms), where
    this build's process placed the 1,000-row vector's 8 KB buffer off a page boundary and the import
    copied it.

- Chunked import: a column held as many Arrow arrays (a pyarrow `ChunkedArray`, a multi-chunk Polars
  Series, one column of a stream of arrow-rs `RecordBatch`es) imports in one call, each chunk written
  straight into the final Metal buffers, with no concatenated copy first.
  Each chunk's offset, length, validity bitmap (or its absence) and null count (-1 included) are
  honoured; the result equals the import of the concatenation. It takes the integer, float, float16,
  boolean, null, decimal, temporal, interval and fixed_size_binary types, utf8 / large_utf8 / binary /
  large_binary and utf8_view / binary_view; dictionary, nested, run-end encoded and extension columns
  are concatenated first, as before.
  - C ABI: `am_import_chunks(schema, arrays, n, &out)` and `am_import_chunks_supported(schema)`.
    Swift: `importArrowChunks`, `chunkedImportSupported`. Rust: `Array::from_arrow_chunks` and
    `Source::from_batches`. Python: `am.array` / `MetalArray.from_arrow` of a multi-chunk
    `ChunkedArray`, and through it `am.query`, `am.scan` and `am.write_parquet` over a pyarrow Table
    or Polars DataFrame, the DuckDB bridge's `from_duckdb`, and the Polars `MetalEngine` for a
    multi-chunk column of an in-memory frame. A one-chunk `ChunkedArray` imports its chunk as it is (`combine_chunks` copied it).
  - Copy threads: a measured policy, `ImportThreads`. `Benchmarks/import_threads_policy.py` derives
    its tables from a sweep of 1 to 16 threads at 100,000 to 50,000,000 rows
    (`Benchmarks/results/import_threads_2026-09-30.csv`) with one rule per import: a thread count is
    allowed when its CPU time is at most max(32 ms, 2x the one-thread import's), and the policy takes
    the fewest threads within 5% of the fastest allowed count. Copies have no CPU limit from the size
    where the limit costs wall time (the smallest measured size from which some type and chunk layout
    is more than 5% slower under the limit than at its fastest count, at that size and every larger
    one: 381 MiB, 50M int64 rows); there a copy takes the fastest count. The copies (values, string
    bytes, offsets, bitmaps, view data buffers) use 1-2 threads below 5.4 MiB written, 8 up to 108 MiB,
    12 up to 341 MiB and 16 above; the utf8_view / binary_view view pass 4 to 12 threads by the bytes
    of views (8 from 216 MiB). The pieces are handed out one at a time, so a thread on a slower core takes
    fewer. `am_set_import_threads(n)` / `am_get_import_threads()` (C), `am.set_import_threads` /
    `am.get_import_threads` (Python), `arrowmetal::set_import_threads` / `import_threads` (Rust),
    `ImportThreads.limit` (Swift) and the environment variable `ARROWMETAL_IMPORT_THREADS` cap every
    step at n threads; 1 keeps the import on the calling thread, 0 is the policy.
  - The utf8_view / binary_view view pass is C with NEON intrinsics (`Sources/CArrowMetalCopy`): four
    views per `vld4q_u32` step, each out-of-line view given its merged buffer index and offset base and
    checked (length, offset, buffer index, byte range) with vector selects, no branch per view; a
    block of 2,048 rows holding a view that fails the check is redone view by view, and that view
    reads as the empty string, as after the single-array import.
  - Measured on an M4 Max with `Benchmarks/chunked_import_bench.py`, three columns of 50M rows, each
    case re-timed alone over eight rounds of 100 runs alternating with the build before the thread
    policy and the NEON pass, which copied on all sixteen cores
    (`Benchmarks/results/chunked_import_2026-09-30.csv`); `combine_chunks` and import, that build's
    chunked import, and this one, in 16 chunks / in 6,104 chunks of 8,192 rows, wall time and (CPU
    time): int64 16.5 (16), 6.52 (91), 6.42 (99) ms / 21.4 (21), 14.38 (96), 13.88 (106) ms; float64
    16.5 (17), 6.51 (90), 6.43 (98) / 21.2 (21), 14.11 (98), 13.74 (108) ms; utf8 35.1 (35), 13.41
    (182), 13.21 (198) / 47.6 (48), 22.15 (209), 21.27 (227) ms; utf8_view 372.6 (362), 31.19 (392),
    14.26 (111) / 379.3 (528), 54.26 (564), 38.96 (299) ms. The 50M copies take 1.09-1.11x the CPU time
    of the all-core build; at 10M rows the copies take 0.54-0.87x of it and 0.92-0.99x its wall time,
    at 20M and 30M within 1.3% of its best time at 0.81-1.22x its CPU time, and the utf8_view pass
    takes 0.28-0.56x its CPU time at 10M and 50M rows. utf8_view imports 1.08x the time of utf8 in 16
    chunks and 1.83x in 6,104 chunks, where its data buffers are copied (2.7x and 2.5x before the NEON
    pass). The DataFusion rule's sorts take 0.93-0.99x of that build's time at 50M rows (0.91-1.04x
    its CPU time) and 0.95-1.05x at 10M rows (0.54-0.88x)
    (`datafusion/results/datafusion_sort_import_2026-09-30.csv`).

- A copy-free import checks that the producer's pages are mapped with `mach_vm_region` (one call per VM
  region) instead of `mincore` (one entry per page). Importing three page-aligned 50M-row int64
  pyarrow columns took 15.71 ms and takes 0.05 ms (10M rows: 3.10 → 0.02 ms; 1M rows: 0.32 → 0.01 ms;
  `Benchmarks/results/chunked_import_2026-09-28.csv`, the int64 rows' `single_import_wall_ms`, best
  of two rounds). The pyarrow columns measured
  (`pa.array` from numpy, compute results, `combine_chunks`; int64 and float64 at 1M, 10M and 50M rows)
  and arrow-rs `concat` results (int64, float64, utf8 at 1M rows and more) were page aligned, so their
  import is the probe alone. `MetalEngine(shapes="all")` with the import cache cleared, 50M rows
  (`Benchmarks/polars_engine_bench.py`, three alternating rounds, best of 5;
  `Benchmarks/results/chunked_import_polars_2026-09-28.csv`): filtered sum
  17.7 → 6.4 ms, group-by over two keys 60.6 → 50.1 ms, 100,000-group sum 23.2 → 14.6 ms, 200-group
  sum 17.9 → 10.0 ms, inner join 30.2 → 21.9 ms, nullable Float64 sort 145.9 → 132.1 ms; with the
  columns already imported every case is within 1.5% of the previous build. At 2M rows (filtered
  sum, two-key group-by, 100,000- and 200-group sums and the join, re-timed with 15 runs per round)
  the cases with the cache cleared take 0.60-0.89 of the previous build's time, and under the default
  `MetalEngine()` 0.77-1.05; the 1.05 is the 200-group sum, which the default leaves to Polars below
  its crossover, so no import runs in it (re-timed with 40 runs: 1.26 against 1.21 ms).

- A utf8_view / binary_view array with more than 64 data buffers (an arrow-rs or pyarrow
  concatenation of view arrays keeps every input's buffers) has its data buffers copied into merged
  buffers on import instead of each being wrapped and bound: a pyarrow `combine_chunks` of three 50M-row
  utf8_view columns with 6,104 data buffers each imports in 26.5 ms and 274 CPU-ms
  (`Benchmarks/results/chunked_import_2026-09-30.csv`), against 150.5 ms and 143 CPU-ms when each
  buffer was wrapped (`Benchmarks/results/chunked_import_2026-09-28.csv`).

- Sort options per key: the null placement (`nulls` first or last, in either direction) and the float
  order. `float_order="ieee"` is the order every sort has used (Arrow C++'s: -0.0 ties +0.0, NaN next to
  the nulls) and stays the default, unchanged. `float_order="total"` is IEEE 754 totalOrder, the order
  arrow-rs and DataFusion use (-NaN < -inf < … < -0.0 < +0.0 < … < +inf < +NaN; descending is the
  exact mirror). Both are part of the radix sort's key map and null partition, so neither adds a key or
  a pass; a single-key sort followed by a limit stays a GPU top-k with either option.
  - Swift: `argsort` / `sorted` / `topK(_:largest:nullPlacement:floatOrder:)`, `argsortIndices`,
    `sortedValues`, `lexsortIndices(_:descending:nullPlacements:floatOrders:)`,
    `MetalRecordBatch.sorted(by: [SortKey])`, and `SortKey(_:descending:nullsFirst:floatOrder:)`.
  - C ABI: `am_argsort_ex2`, `am_sort_ex2`, `am_top_k_ex`, `am_lexsort_ex2` (per-key arrays). The
    existing entry points are unchanged.
  - Plan grammar: a `sort` key may be `[column, descending, {"nulls": "first", "float_order":
    "total"}]` or `{"column": …, "descending": …, "nulls": …, "float_order": …}`, and the `sort` node may
    carry `nulls` / `float_order` defaults. A `[column, descending]` key parses and runs as before.
  - Python: `float_order=` on `MetalArray.argsort` / `sort`, `null_placement=` and `float_order=` on
    `top_k`, per-key lists on `lexsort_indices`, and `null_placement=` / `float_order=` on the lazy
    `sort`. Rust: `Array::argsort_with` / `sort_with` / `top_k_with`, `arrowmetal::lexsort`, and
    `SortOptions` (with `From<arrow::compute::SortOptions>`, which selects totalOrder). Go, Node and R:
    the entry below.
  - Measured on an M4 Max with `Benchmarks/sort_options_bench.py`: the builds before and after, in
    one process and timed alternately, best of five
    (`Benchmarks/results/sort_options_2026-09-28.csv`). With no options, every sort entry point stays
    within 1.5% of the previous build at 10M and 50M rows (argsort of int64 / float64 / float32 / utf8,
    the sorted copy, a two-key lexsort, top-k, and plan sorts). At 1M rows the rows differ by up to
    6.5% in either direction (a two-key lexsort 2.42 → 2.58 ms, float64 top-k 1.24 → 1.17 ms).
  - A float64 key in arrow-rs order through the plan runner, 50M rows, as one key with the options
    against the same order written with helper keys (`with_columns` adding an is-null key, a NaN key
    and a signed-zero key, then a sort over them): ascending 71.4 ms against 98.3 ms; descending with
    nulls first 72.6 ms against 150.7 ms; descending with nulls first and `limit 100` 3.1 ms against
    151.3 ms, because the one-key form stays a top-k. With 10% nulls: 75.5 / 76.2 / 0.19 ms against
    108.9 / 169.5 / 170.4 ms. The one-key totalOrder sort costs what the int64 sort costs (69.4 ms). A
    float64 sorted copy in totalOrder takes 31.0 ms against 41.3 ms in IEEE order: the totalOrder key
    map is invertible for every value, so no row is gathered.

- `count(expr)` in a plan's `group_by` is the number of non-null values of `expr` in each group for a
  column of every Arrow type, read from its validity bitmap alone. It had two wrong results when another
  aggregate of the same `group_by` took the per-aggregate kernels (a `sum`, `mean`, `min` or `max` over
  Float64): `count` of a Float64 column failed with "group-by over Float64 values: cast to Float32
  first", and `count` of a column of any type other than the integers, floats and boolean (utf8,
  binary, temporal, decimal, dictionary, nested) returned the group's row count, nulls included: 4 for
  `count(s)` over `["a", null, "b", null]`, where the answer is 2. Alone, `count` of a utf8 column was
  rejected ("group_by count of a utf8 expression"); it now runs, and so does a whole-table `count` of
  it. A `count` no longer decides between the fused and the per-aggregate group-by. Direct callers of
  the plan runner were affected (the Swift `LazyFrame`, `am.scan(...)` in Python, `am_plan_run`, the
  Rust `run_plan` and the other bindings over it). The Polars `MetalEngine` was not: it does not
  translate a `count` over a String column, and translates one over Float64 or Boolean as a sum of
  validity bits.
- The streaming group-by (`am_stream_group_by`, `stream.group_by(...)` in Python) returned the row
  count for `count(column)` over a boolean, decimal, dictionary, list, struct and other non-numeric,
  non-string column: 667 per group where 500 of the rows were non-null. It counts non-null values
  now. With a dense key count, a key whose rows were all null in the first counted or summed column
  was left out of the result; it is a group, with a count of 0.
- `am_group_by` op 5 (count of values) takes a Float64 column, which it rejected, and a column of any
  other type. `am_group_agg_ex` op 2 (`hash_count`) takes every type, as the header states; it rejected
  utf8, binary, decimal, dictionary and nested columns. The fused stream join aggregate's `count` takes
  a column of any type.
- The buffer pool's eviction order no longer grows with every reuse of a pooled buffer. `take` left
  its entry behind and eviction removed the first element of that array, so a long process spent more
  time copying it with every eviction: 20,000 evictions after 300,000 reuses took 7.0 s and take 1.3 s
  now, most of it the reuses.
- `docs/COVERAGE.md` has a generated table of the differential matrix per Arrow compute function: the
  cases, passes, documented divergences and skips of every function name the matrix reaches, and the
  operations that check no Arrow function, rendered by `python/tests/coverage_report.py` from the
  per-cell record of a run (`docs/data/differential_coverage.json`); `docs/ARROW_FUNCTIONS.md` gains the
  count of names each section's matrix cases reach. `differential_report.py` compares every full default
  run with the record and exits 3 when a cell differs; `test_coverage_report.py` checks the operation
  assignments, the record's cells and both pages, and reruns a seeded sample of cells.
  `differential_report.py --sample N --seed S` runs a seeded sample of the matrix.
- Pull requests run a conformance subset on GitHub's macOS runner (`.github/workflows/ci.yml`,
  `.github/scripts/conformance_subset.sh`): the Swift build and release tests, a seeded 2,000-case sample
  of the differential matrix, the standalone differential tests, the coverage-table tests, the Polars
  engine grid without its 100,000-row tables over three column types, and the DataFusion crate's rule
  tests, printing the summary lines of the full local run. On the runner's virtual GPU a case or pytest
  failure carrying the pipeline-creation error is rerun and the rerun is reported.
- `python -m arrowmetal.bench`: the Share it block is one piece that parses back into the fields of the
  "Benchmark result" issue form (`arrowmetal.bench.parse_share_block`, `form_fields`): chip, macOS,
  machine, versions, the run, a `--parquet` file's shape, the router table in force (its path with the
  home directory as `~`) and the result table. The form gains chip and macOS version fields, and the
  printed link prefills them. `--calibrate` now runs before the report, so the block names the table it
  wrote. docs/BENCHMARKS.md says how to submit a result.

- DuckDB rewrite benchmark (`Benchmarks/duckdb_rewrite_bench.py`): DuckDB and the rewrite alternate
  over three rounds (`--rounds`), each with an untimed warm-up of at least 100 ms before five timed
  runs; the file records the best and median wall time and each side's first run after 500 ms of
  idle. Run again on 2026-10-02 (`Benchmarks/results/duckdb_rewrite_2026-10-02.csv`, which the `auto`
  floors and `test_measured_floors_are_in_the_benchmark_results` now cite): the same four floors, every
  query `auto` rewrites 1.09x to 5.03x faster than DuckDB on the best run and 1.04x to 4.66x on the
  median (1.09x to 5.93x in `duckdb_rewrite_2026-09-24.csv`). On the first run after idle, five of the
  thirteen rewritten query-size pairs are behind DuckDB's own first run (0.47x to 0.99x); docs/DUCKDB.md
  lists them.

## 0.3.0 — 2026-09-26
Everything below is new in 0.3.0. `MetalEngine()` decides per subtree from measured crossovers: in the
default benchmark (194 case-size pairs at 2,000,000 and 50,000,000 rows) it took 62 pairs, 42 of them
group-bys, every one ahead of the faster Polars engine, 1.21x to 9.42x
(`Benchmarks/results/polars_engine_bench_2026-09-26-final3.csv`). The engine takes a Polars
`scan_parquet` of one local file and reads it on the GPU. The C Data import and export take `utf8_view`
/ `binary_view`, the string kernels run on that layout, and Polars' String columns are handed over in
it. A whole-file Parquet read of the 50,000,000-row, 8-column files through a fresh open is 65 ms
(Snappy), 54 ms (LZ4) and 38 ms (uncompressed), against Polars' 95, 73 and 63 ms in the same run, with
Snappy and LZ4 pages decompressed by the host and the GPU at the same time
(`Benchmarks/results/parquet_bench_2026-09-26-split.txt`). `python -m arrowmetal.router calibrate` fits
the router's table on the Mac it runs on, and `explain` prints a decision with its reason and the
measured points behind it. The conformance grids compare the Polars engine with Polars (12,597 cases)
and the DuckDB rewrite with DuckDB (33,376 cases) bit for bit, with 0 unclassified differences. A
group-by over 2^24 groups or more returns the right Float64 and Float32 sums and means, products and
lists. The wheel carries the Polars expression plugin, so all four Polars tiers run from
`pip install`.

- Parquet Snappy and LZ4 pages are decompressed by the host and the GPU at the same time, split page by
  page. A read's router (`DecodeRouter`) orders every Snappy and LZ4 page of the columns it stages by how
  token-dense its header says it is (its ratio: at or below 1.0 a literal, above 1.05 token-dense), and
  gives the host the densest ones until the host's share, spread over its cores, is predicted to finish
  with the GPU's, from measured per-byte costs on each side: a 160 KB token-dense page takes one CPU core
  41-81 µs and the GPU 12-15 ms on a SIMD group or 37-60 ms on a thread, while 1.2 GB of literal pages
  take the GPU 10 ms and 16 host threads 19 ms from a fresh mapping (docs/PARQUET.md, "Decompression").
  ZSTD, GZIP and BROTLI stay host-only in the same schedule. The GPU dispatch is committed first (slowest
  pages first), the host decodes its pages on every core while it runs, and the read waits once before
  the value kernels; the host's pages sit in their own page-aligned range of the staging buffer. A new
  bounds-checked `LZ4Host` decoder makes the kernels' checks with their outcomes; `SnappyHost` copies 8
  and 16 bytes at a time inside the page and the slot. This replaces the 16-page host rule for Snappy and
  the 2,048-page rule for the page-per-thread kernel. On the 50,000,000-row, 8-column files a whole-file
  read through a fresh open is 65 ms (Snappy) and 54 ms (LZ4), against 108 and 96 ms before and against
  Polars' 95 and 73 ms and pyarrow's 160 and 159 ms in the same run; it takes 674 and 508 CPU-ms, against
  80 and 78 before and Polars' 1,283 and 1,007 (`Benchmarks/results/parquet_bench_2026-09-26-split.txt`,
  `parquet_cache_2026-09-26-split.csv`; run conditions in `bench_conditions_2026-09-26-split.txt`). A
  10,000,000-row, 7-column pyarrow-default Snappy file reads in 25.4 ms against 67.5 ms.
  `ARROWMETAL_PARQUET_DECODE=host|gpu|lane` sends every Snappy and LZ4 page to one decoder. Tests: every
  fixture on every decoder against the split and against pyarrow, the 240 damaged files on each decoder,
  the host decoders against byte-at-a-time references and under damage between guard pages, the router
  and the staging layout (`DecompressSplitTests`, `ParquetTests`, `test_parquet.py`).
  `Benchmarks/parquet_bench.py` labels ArrowMetal's row `arrowmetal`.
- `MetalEngine()`'s default (`shapes="measured"`) decides per subtree from measured crossovers instead
  of taking large sorts only. Each translated subtree has shape classes (`rowwise`; `aggregate`,
  `group_by` and `group_by_multi` per aggregate family `sum`, `count`, `mean`, `minmax`; `sort`,
  `sort_helper_keys`, `top_k`; `join:inner|left|semi|anti`; `distinct`), a dtype class (`string` when a
  String column is among its inputs) and an input (in-memory frames, or a Parquet file judged by its
  footer's row count). It runs on Metal when its input rows are at or above the crossover of every
  class in it: the largest of the engine table (`python/arrowmetal/_engine_crossovers.py`, fitted by
  the new `Benchmarks/polars_engine_crossover.py` from `Benchmarks/results/polars_engine_crossover_2026-09-26-final.csv`,
  93 in-memory cases at eight sizes from 250,000 to 50,000,000 rows and the Parquet cases at six sizes
  from 1,000,000 to 50,000,000, best of 7, run conditions in `bench_conditions_2026-09-26-final.txt`),
  the router table in force for the kernels it routes, and the sort kernels' crossover against the
  fastest CPU library. Three rules sit on the fit, each kept in the table: a case counts as ahead when
  its time x 1.15, or x 1.35 for a shape with a String column, is at most the faster Polars engine's
  (`MARGIN`; a String shape's advantage grows slowly with size, the String sort being 0.98x at 1M rows
  and 1.37x at 5M); a shape with a String column is taken from 5,000,000 rows at the earliest
  (`STRING_FLOOR`; below it the String sorts are 1.2x and 1.38x in the sweep, inside the benchmark's
  noise band); and the default takes a shape from 1.5 times its fitted crossover (`HEADROOM`; the fit
  interpolates between sizes measured 2-2.5x apart, and shapes just past it were within run-to-run
  noise of Polars). The table keeps the fit as `fit` and what the default uses as `rows`. Taken:
  sorts from 1,026,501 rows and helper-key sorts from 1,000,000 (the sort kernels), numeric-key left
  joins from 1,875,000 input rows, inner joins from 2,029,827 and anti joins from 3,727,959, `unique`
  from 5,494,090, sorts of a Parquet file from 1,500,000, helper-key sorts and `unique` with a String
  column from 5,000,000 and sorts with one from 6,301,531; group-bys by their number of groups (next
  entry). Whole-frame aggregates, top-k, semi joins, row-wise shapes and the other String shapes are
  not taken. `shapes="all"`, `min_rows=` and a new explicit set of class names
  (`shapes={"sort", "join"}`) override it. Each taken subtree's report entry carries `rule`, `shape`,
  `dtype_class` and `input`, and each node the policy leaves has a `Kind#id: rule: ...` line ("900,000
  input rows is below the 2,029,827-row crossover for join:inner (...)").
  `arrowmetal.polars_engine.placement_rules()` lists the table; `SHAPE_CLASSES` replaces
  `MEASURED_SHAPES`, and `MetalEngine().min_rows` is `None` unless given.
  `Benchmarks/polars_engine_bench.py` gains 85 cases and `--crossover`;
  `python/tests/test_engine_policy.py` tests the policy.
- `MetalEngine()` judges a group-by by its number of groups. The crossover sweep has a group-by grid
  (each aggregate family over one int32 key and over two, keys drawn from 200, 1,000, 10,000, 100,000
  and 1,000,000 values and from half the rows) and records each group-by's group count; every
  group-by class is fitted per bucket of group counts (200, 1,000, 10,000, 100,000, 1,000,000, and at
  least a quarter of the input rows), each bucket from the worst of its cases at each size
  (`_engine_crossovers.GROUPS`, `arrowmetal.polars_engine.group_placement_rules()`), with the margin
  and headroom above. The bucket of at least a quarter of the rows is never taken (`UNTAKEN_BUCKETS`):
  the sweep is not monotone there, the one-key count over 0.43 times as many groups as rows running
  0.78x, 1.9x, 4.04x, 2.21x and 1.18x the faster Polars engine from 2M to 50M rows. At plan time the
  engine estimates the group count of a group-by whose keys are columns of one in-memory input frame:
  the distinct key tuples of a fixed-seed stratified sample, scaled by the bias-corrected Chao1
  estimator, from 512 sampled rows and four times more until every count in the estimate's range gets
  the same decision (at most 65,536 rows); the samples are cached per frame, key columns and size
  (`clear_group_estimates()`), so the same frame gets the same estimate and decision on every collect
  and in every process. A Parquet file's footer distinct counts are read when every row group states
  them. Taken now: over 10,000 and 100,000 groups every numeric group-by class, from 1,082,526 to
  16,235,764 rows by class and bucket; over 1,000,000 groups every class but the one-key mean, from
  7,500,000 (7,885,821 for the two-key mean); over two keys the count and min/max also at 200 groups
  and every family at 1,000; the (String, int32) sum over about 1,000,000 groups from 9,744,372. Not
  taken: one-key group-bys over 200 or 1,000 groups, and every group-by over a quarter of the rows or
  more; a group-by with no estimate (a computed key, two group-bys in one subtree) is judged by its
  class row, which takes the two-key count from 26,547,327 rows, the (String, int32) sum from
  9,744,372 and no other numeric group-by. The report names the estimate in the rule ("estimated 191
  groups over (region), a Chao1 estimate from a 512-row sample, 189 to 196: below the measured band
  for group_by:sum at 50,000,000 input rows (taken at 3,163 to 3,162,277 groups; ...)") and lists each
  probe with its time (`last_report.groups`). In `Benchmarks/results/polars_engine_bench_2026-09-26-final3.csv`
  (the 93 in-memory cases at 2M and 50M rows and the 50M Parquet cases, 194 case-size pairs; run
  conditions in `bench_conditions_2026-09-26-final3.txt`) the default took 62 pairs, 42 of them
  group-bys, every one ahead of the faster Polars engine, 1.21x to 9.42x; in the 132 pairs it left
  to Polars its time was 0.62x to 1.31x Polars' in-memory time where that is 5 ms or more.
  The probe takes 66 to 461 µs at 50,000,000 rows (0.10% to 1.19% of the group-by it decides) and 50
  to 393 µs at 2,000,000 (1.09% to 4.90%), median of 9 cold collects under the earlier group-count
  table (`Benchmarks/results/group_probe_2026-09-26.csv`, from the new `Benchmarks/group_probe_bench.py`);
  in the default benchmark's process, which holds every case's frames, its median is 99 µs at 2M and
  144 µs at 50M, and it reaches 13.5 ms on two-key frames with 0.43 times as many groups as rows at 50M.
- The crossover sweep's `(v3)` case found ArrowMetal's group-by returning wrong Float64 sums and means from 16,777,216 groups (most groups null); fixed in the core (below), so the engine needs no guard for it.
- Parquet reads, cold and warm. On the 50,000,000-row, 8-column benchmark files a whole-file read
  through a fresh open is 108 ms (Snappy), 96 ms (LZ4) and 41 ms (uncompressed), against 369, 340 and
  250 ms in `parquet_bench_2026-09-25-quiet.txt` and against Polars' 99, 74 and 67 ms in the same run,
  with 78-91 ms of process CPU against 760-1330 for pyarrow and Polars; time to first compute is
  9-13 ms (Polars 16-22); a one-column read through a fresh open is 6.9-12.2 ms, against 149-191 ms
  before (`Benchmarks/results/parquet_bench_2026-09-26-quiet.txt`, `parquet_cache_2026-09-26-quiet.csv`;
  run conditions in `bench_conditions_2026-09-26-quiet.txt`). What changed
  (docs/PARQUET.md, "The file's bytes are the GPU's bytes" and "Decompression"):
  - the file is mapped read-only and shared: the first kernel to read a wrapped range makes it resident
    for the GPU at 7-10 ms per GB, against 67-78 ms per GB for the private writable mapping, which stays
    as the fallback for a device that will not wrap read-only memory and on virtualised GPUs;
  - wrapping the reader's own mapping skips `MetalArrowBuffer.wrapOrCopy`'s `mincore` probe, which took
    about 35 ms over 2 GB;
  - a projection whose chunks fill less than four fifths of the bytes they span maps them side by side
    (`MappedView`) and wraps only them; a column whose chunks span 4 GiB or more of a larger file now
    reads (the limit is 4 GiB of one column's chunks in one read);
  - page headers are parsed in parallel across the read's chunks and kept on the handle;
  - dense fixed-width values and all-dictionary code buffers are no longer zero-filled before kernels
    that write every slot (the padding still is), and dictionary codes get their row group's base as they
    are decoded instead of in a second pass;
  - ZSTD pages decode in runs sharing one `ZSTD_DCtx` instead of a fresh context per page;
  - token-dense Snappy and LZ4 pages (output at least 1.25x the input, in dispatches of at least 2,048
    such pages) decode one page per thread, and a read decompresses the pages of all its flat columns in
    one dispatch per codec before decoding them;
  - a closed file is unmapped on a background queue.
  `ARROWMETAL_PARQUET_PROFILE=1` prints per-phase times and minor faults of each open and read.
  ParquetTests adds reads of every fixture through both mappings, one-column and row-group reads through
  column views, both decompression kernels on every Snappy and LZ4 fixture, and 240 damaged files through
  the page-per-thread kernel; `test_parquet.py` adds 2 to 400 pages a chunk in ZSTD, LZ4 and Snappy.
- `python -m arrowmetal.bench`: one seeded 10,000,000-row dataset (drawn with `pyarrow.compute` from
  SplitMix64 streams, so nothing beyond `pip install arrowmetal` is needed), sum, filter, sort and group-by sum
  through pyarrow (and Polars when installed) and through ArrowMetal, each answer checked against
  pyarrow, one table for the Mac it runs on with a ready-to-paste block; `--rows`, `--json`, `--quiet`,
  `--no-share`, `--no-polars`. A GitHub issue form (`.github/ISSUE_TEMPLATE/benchmark_result.yml`)
  takes that block (docs/TESTING.md, `python/tests/test_bench.py`).
- Router table per machine: `python -m arrowmetal.router calibrate [--quick] [--out PATH] [--csv PATH]`
  runs the router check sweep on the Mac it is run on (the sweep moved from `Benchmarks/router_check.py`
  into the package, which that script now calls), fits it with the code `Benchmarks/router_table.py`
  uses (`python/arrowmetal/_router_fit.py`) and writes `~/.arrowmetal/router/<chip>.json` with the chip,
  core counts, Metal device, date, ArrowMetal version, grid and every measurement. At first use the
  router takes `ARROWMETAL_ROUTER_TABLE` (a path, or `shipped`), else that file for this chip, else the
  shipped table; an operation the sweep did not bring to a crossover keeps its shipped row.
  `python -m arrowmetal.router explain <op> <rows> [--dtype] [--nulls] [--keys] [--json]` prints the
  decision, its reason, the table row and the two measured points its crossover was fitted between, and
  whether the table is the shipped one or this machine's. `router_table.py --json-out` writes the shipped
  table in the same JSON format, and `python -m arrowmetal.bench --calibrate` runs the quick calibration
  after the benchmark. C: `am_router_load_table`, `am_router_table_info`, `am_router_decide`,
  `am_router_explain`; Swift: `Router.table`, `Router.loadTable(path:)`, `Router.useShippedTable()`,
  `Router.explain`, `RouterCrossovers`; Python: `am.router_table()`, `am.load_router_table()`,
  `am.route_decision()`, `am.explain_route()`. `am_router_crossover`, `Router.crossoverRows` and
  `am.router_crossovers()` report the table in force. The Swift and Python test harnesses pin the
  shipped table unless `ARROWMETAL_ROUTER_TABLE` is set (docs/CROSSOVER.md).
- Router determinism: `Router.route`, the rule every routed call goes through, is a pure function of the
  operation, value type, row count, mode, batch state and table row; nothing is timed at call time.
  `python/tests/test_router_calibrate.py` checks 200 (operation, size) pairs for the same decision
  across 1,000 calls and across two processes, and `RouterTests.testRouteIsPure` checks the Swift rule.
- `python -m arrowmetal.bench --parquet FILE`: the same report on the user's own Parquet file. It reads
  the file's integer, floating-point and string columns with `pyarrow.parquet.read_table`,
  `polars.read_parquet` and `am.read_parquet`, then runs sum and `filter > median` on the largest numeric
  column and group-by sum keyed on the lowest-cardinality integer or string column, CPU against Metal,
  each ArrowMetal answer checked against pyarrow's. The Share it block and the prefilled issue link
  (title and the form's `share` field) carry the row count, column count, row groups, size, codecs and
  the timings, never the path, column names or values. A file whose columns would take more than a
  quarter of physical memory is refused with the limit printed; a file with no usable column gets one
  line saying so. On a generated 10,000,000-row Snappy file (M4 Max): read 134.58 ms against Polars'
  16.75 ms, filter 1.12 ms against 4.50 ms, sum 1.40 ms against 0.99 ms, group-by sum over a 5-value
  string key 18.25 ms against 6.82 ms (`python/tests/test_bench.py`).
- The wheel carries the Polars expression plugin (tier 2): `python/build_wheel.sh` builds
  `polars-plugin/` with cargo against the `libArrowMetalC.dylib` it bundles, and packages
  `arrowmetal/_lib/libarrowmetal_polars.dylib` with its rpath set to `@loader_path` and local symbols
  stripped. `arrowmetal.polars_plugin.plugin_path()` takes the packaged plugin first when Python loaded
  the packaged `libArrowMetalC.dylib`, and a cargo build first when `$ARROWMETAL_LIB` or a development
  build is loaded. `scripts/check_wheel.sh` installs a wheel with its `polars` extra into a fresh
  virtualenv with a scrubbed environment and no cargo, runs all four Polars tiers, `bench` and
  `bench --parquet`, and checks that one `libArrowMetalC.dylib`, the packaged one, is loaded; it passed
  with polars 1.44.2 and pyarrow 25.0.1, NumPy not installed. The wheel is 8.2 MB (3.2 MB without the plugin) (docs/POLARS.md, Install).
- `MetalEngine` (tier 4) no longer imports NumPy: the scalar-divisor reciprocal is computed with Python
  floats, identical to the NumPy result on 800,046 checked values including zeros, infinities, NaN and
  subnormals. NumPy is not installed by the wheel, pyarrow or Polars, and the engine raised
  `ModuleNotFoundError` without it.
- The `polars` extra is `polars>=1.44,<1.45`, the minor the packaged plugin's ABI matches (it was
  `polars>=1.0`). Tiers 1 and 3 run on any `polars>=1.0`; tier 4 is tested on 1.44.1 and 1.44.2
  (docs/POLARS.md, "Which Polars").
- `MetalEngine` takes a Polars `Scan` of one local Parquet file: the file is read on the GPU with
  Polars' projection as the column list, the scan's predicate runs as a GPU filter over the read, and
  its comparisons that row-group and page statistics can judge the way Polars compares (integers;
  Strings `==`/`!=`; floats `<`, `<=`, `==` only, so NaN rows under `>`, `>=`, `!=` are never skipped)
  also go to the reader. Several files, hive partitions, URLs, `row_index_name`, `n_rows`,
  `include_file_paths`, `schema=`, unsupported dtypes, CSV and NDJSON scans stay with Polars, named in
  `engine.last_report`, whose entries now list each file read, its filters and the row groups and
  pages skipped. The defaults take a scan subtree on the same terms as an in-memory one. 50M rows:
  a sort of two columns is 4.4-7.6x the faster Polars engine through a freshly opened file and
  4.7-8.7x with the file open; `Benchmarks/results/polars_engine_scan_2026-09-26-quiet.csv`,
  `polars_engine_bench.py --scan-only` (docs/POLARS.md, "Parquet scans").
- A plan with `scan_ipc` under `MetalEngine` collects on Polars instead of failing: polars 1.44.1
  raises `NotImplementedError` when an engine views that node, and the engine now leaves the node,
  and what is above it, to Polars with that reason.
- Open-file cache for Parquet: `read_parquet(..., cache=True)` / `read_parquet_table(..., cache=True)`
  keep the opened, mapped file across reads, keyed by real path, inode, modification time and size
  (a changed or replaced file is opened afresh), LRU-bounded by 16 files and a quarter of physical
  memory (`parquet_cache_limit`), with `parquet_cache_info` and `clear_parquet_cache`. On the 50M-row,
  8-column files a one-column read is 6.9-12.2 ms through a fresh open and 3.2-7.6 ms through the
  cache (`Benchmarks/results/parquet_cache_2026-09-26-quiet.csv`, `parquet_bench.py --cache`;
  docs/PARQUET.md, "The open-file cache").
- Parquet SNAPPY dictionary pages, and SNAPPY dispatches of at most 16 pages, are decompressed on the
  host by a bounds-checked decoder instead of one GPU SIMD group per page. A 1,000,000-row file with
  an `int64` and a `float64` column in pyarrow's defaults read in 102-106 ms before (94 ms of it one
  790 KB dictionary page) and 20-36 ms after; five columns of a 10,000,000-row, 7-column SNAPPY file
  with the file open, 221 ms before and 57-66 ms after (docs/PARQUET.md, "Decompression").
- `am_parquet_column_null_count` / `ParquetFile.column_null_count`: a top-level column's null count from
  the footer (0 for a required column, else the sum of the row groups' statistics), without reading data.
- Engine conformance grid: `python/tests/engine_report.py` runs the Polars engine against
  `lf.collect()` and the DuckDB rewrite against DuckDB with the rewrite off, over generated shapes x
  dtypes x null patterns x sizes (0 to 100,000 rows), compares bit for bit, classifies every
  difference against the documented divergences and exits 1 on an unclassified one; `--csv-dir`
  writes the summary and per-shape CSVs. Recorded run: Polars 12,597 cases, 12,392 pass, 32
  documented (float summation order), 0 unclassified, 173 not taken; DuckDB 33,376 cases, 21,844
  pass, 0 documented, 0 unclassified, 11,532 not taken
  (`Benchmarks/results/engine_conformance_2026-09-25.csv`, docs/COVERAGE.md "Engines").
  `python/tests/test_engine_conformance.py` runs the grid without its 100,000-row tables.
- Polars engine, answers the grid found different from Polars' and now the same:
  a true division by a scalar and a float multiply by -1 over a column of one row, which Polars
  computes element-wise (the engine chooses by the input's row count, counting it when the plan runs
  if a filter or join decides it); `min`/`max` over a column or group holding both 0.0 and -0.0
  (Polars answers -0.0 and 0.0); a Float32 `mean`, which Polars accumulates in Float64 (docs/POLARS.md,
  Tier 4).
- Polars engine: a sort by a nullable Date, Datetime, Duration or Time column with nulls first
  (Polars' default) runs on Metal; its validity key comes from the in-memory frame, where it used to
  be an expression ArrowMetal's compiler does not read, which left the sort to Polars.
- Expression parser: a `u64` literal above 2^63 - 1 is accepted (held as its bit pattern), so a
  Polars plan comparing a UInt64 column with such a value runs on Metal.
- docs/DUCKDB.md states two shapes the extension leaves to DuckDB: an ungrouped query whose
  aggregates are all counts, and an input DuckDB has already replaced with an empty result.
- Polars engine, every collect path explicit (docs/POLARS.md, "Collect paths"): `collect`,
  `head(n).collect`, a `pl.Config` engine affinity set to a `MetalEngine`, `pl.collect_all`,
  `engine.profile(lf)` and the new `engine.explain(lf)` (Polars' optimised plan followed by the
  placement report, with nothing run) run on Metal; `collect_async`, `collect_all_async`,
  `collect_batches`, `collect(background=True)` and every `sink_*` run the whole plan on Polars, say
  so in `engine.last_report` and issue a `MetalEngineFallbackWarning` once per process.
  `last_report.path` names the path. `pl.collect_all(lfs, engine=MetalEngine())` collects each frame
  through the engine (Polars' own `collect_all` passes no engine callback), with one report per frame
  in `last_reports`. `sink_batches` through the engine used to fail with a `ComputeError` when
  cloudpickle is not installed (polars 1.44.1 cannot show that Sink node to an engine); it now runs on
  Polars. `lf.explain(engine=)`, `lf.profile(engine=)` and eager `DataFrame` methods never call the
  engine, as the table states.
- Polars engine capability table: docs/ENGINE_CAPABILITIES.md, generated by
  `python/tests/engine_capabilities.py` from 2,523 runs (29 plan shapes x 29 input dtypes x 3 null
  patterns) of `MetalEngine(shapes="all", min_rows=0)`: 1,308 on Metal, 1,089 with Polars with the
  engine's reason, 126 that Polars itself rejects, none different from Polars' answer.
  `test_the_capability_table_is_current` fails when the committed file differs from a fresh run.
- Polars engine version checks: `TESTED_POLARS` is a tuple, `("1.44.1", "1.44.2")`; the full engine
  suite and the capability table are identical on both. `KNOWN_NODE_KINDS` holds the 20 IR node
  classes of those releases; a plan holding another kind, or a node Polars fails to show to the
  engine, stays with Polars whole with the report line `The plan holds an unknown node <kind> in
  polars <version>, so the whole plan stays with Polars.` instead of an error.
  `python -m arrowmetal.polars_engine check` prints the Polars version, the IR version, whether the
  callback API is present, the IR node kinds the engine does not know, and the capability table's
  header; it exits 1 when every plan would stay with Polars. The callback also accepts the
  one-argument call of polars 2.0.0rc2, whose IR version (15, 1) keeps every plan with Polars.
- Polars engine messages: every translation reason in the report is a full sentence
  (`test_every_unsupported_reason_is_a_full_sentence`), and the engine's errors (`raise_on_fail=True`,
  a subtree failing on Metal, a result schema that is not Polars') name the node and the reason and
  end with how to run the plan on Polars instead. `ARROWMETAL_METAL_ENGINE=off` makes every
  `MetalEngine` leave every plan to Polars.
- Strings in the view layout: the C Data import takes `utf8_view` / `binary_view` (`vu` / `vz`) and
  keeps the 16-byte views and the variadic data buffers as Metal shared buffers, without a copy at any
  alignment for the views and data buffers (`MetalArrowBuffer.wrapCovering`); export hands a view
  column back as `vu` / `vz`. The string kernels are written once against a row accessor and
  instantiated per layout: lengths, `hash32`, the four pattern predicates, `str_eq` (scalar and
  array), `is_in` / `index_in`, the gather behind `filter` / `take`, `slice`, the sort keys, the string
  hash table (group-by keys, `dictionary_encode`, `unique`, `value_counts`), the Unicode and ASCII case
  transforms, the trims, `replace`, `repeat`, `slice_codeunits`, the pads, `str_reverse`,
  `count_substring` / `find_substring`, the `ascii_is_*` / `utf8_is_*` predicates, `utf8_center`,
  `utf8_replace_slice`, the fused expression kernels, concatenation of view columns and the host-side
  row passes. The rest (`str_concat`, the splits, `match_like`, `strptime`, the byte-counting pads,
  `utf8_zero_fill`, the byte slices and reversals, casts from strings, the file writers) convert the
  column to offsets + bytes once, on the GPU, and keep it (docs/DESIGN.md, "Strings in two layouts").
  C: `am_string_layout`, `am_string_view_info`, `am_string_view_conversions`; Python:
  `MetalArray.string_layout`, `MetalArray.string_view_import()`, `am.string_view_conversions()`,
  `am.STRING_VIEW_KERNELS`, `am.STRING_VIEW_CONVERTS`; `ARROWMETAL_TRACE_VIEW_CONVERSION=1` prints the
  call stack of each conversion. Swift: `StringViewTests` (8 tests).
- Polars: `from_polars`, the `.arrowmetal` namespaces and `MetalEngine` hand String and Binary columns
  over in Polars' own `Utf8View` layout; `from_polars(..., string_layout="offsets")`,
  `polars_bridge.DEFAULT_STRING_LAYOUT` and `polars_engine.STRING_LAYOUT` select the `large_string`
  path. The tier-2 plugin is unchanged.
- Differential matrix: every utf8 operation also runs with the values imported as `utf8_view` (the
  oracle stays on utf8): 40,824 cases over 46 column types, 0 unclassified; the 1,755 `utf8_view`
  cases give the same pass, fail and skip counts as their utf8 cells. `engine_report.py` takes
  `--dtypes` and `--string-layout`; the Polars grid's 459 String cases pass with 0 unclassified on
  both layouts, with no view column converted.
- Group-by at 2^24 groups and more: the Float64 sum and mean and the Float32 sum and mean (in
  Float64) came back null for most groups once there were 2^24 groups or more, and product and list
  were wrong for those groups. These aggregates reduce one group per 256-thread threadgroup, and a grid
  dimension of 2^32 threads or more wraps on the GPU, so only `groups mod 2^24` threadgroups ran. Every
  one-threadgroup-per-group kernel (also the segmented 64-bit min/max, the variance passes and the
  counting sort's run sort) now dispatches through `Dispatch.perGroup`, which folds the grid into rows
  of 65,536 threadgroups past that width; the 50M-row group-by timings are unchanged. Tests:
  `GroupByGridFoldTests` and `python/tests/test_group_by_2_24.py`, at 2^24 - 1, 2^24, 2^24 + 1 and
  2^24 + 2^20 groups (docs/FINDINGS.md, round 13).

## 0.2.0
Everything below is new in 0.2.0.

Core
- CPU/GPU router: `sum`, `min`, `max`, `compare`, `add`/`subtract`/`multiply`, `filter` (by mask and
  fused `filter(where:)`) and the group-by sum over at most 1,024 keys run a single-threaded CPU loop
  below the crossover table's row count and the GPU kernel at or above it, with byte-identical Arrow
  output on both paths (float sums reproduce the GPU's summation order bit for bit). The crossover table
  is generated by `Benchmarks/router_table.py --from-check` from a `Benchmarks/router_check.py` run of the
  shipped loops (`Benchmarks/results/router_check_2026-09-24.csv`), `multiply` with a row of its own; a
  check against the result took the faster path in 71 of 72 cases
  (`Benchmarks/results/router_check_2026-09-24_after_refit.csv`). The group-by sum is routed for uint64 values kept unsigned
  (`GroupBy.sumUnsigned`) as well. A batch always keeps the GPU, and so does `auto` for float columns,
  for which no crossover is measured. `Benchmarks/router_check.py` times each routed operation under gpu, cpu and auto. `ARROWMETAL_ROUTER=auto|gpu|cpu`, `Router.mode` / `Router.withMode` in Swift,
  `am_router_*` in C, and `am.set_router`, `with am.router(...)`, `am.last_route()` in Python
  (docs/DESIGN.md, "CPU/GPU router").
- The Swift and Python test harnesses and `python/tests/differential_report.py` pin the router to the
  GPU unless `ARROWMETAL_ROUTER` is set, so the suites keep exercising the kernels and
  `ARROWMETAL_ROUTER=cpu` runs them over the CPU loops; the other bindings' suites run under `auto`
  (docs/TESTING.md).

Temporal, timezones and the rest of the type matrix
- The utf8 / binary sort moves its null rows on the GPU: bit 63 of every prefix key, which the seven
  9-bit byte fields leave free, carries the null placement, so the stable radix passes leave the nulls as
  one block in row order at either end and the CPU partition, with the wait for the batch it needed, is
  gone. A plan sort of 10M strings of 1 to 24 bytes with 10% nulls went from 122.7 ms to 42.0 ms (best
  of 7, M4 Max); columns without nulls take the same passes as before.
- The Arrow IPC writer takes every one of these types, nested children recursively: decimal32/64/128/256,
  `float16`, `fixed_size_binary`, the three interval units, `null`, `list`/`large_list`/`fixed_size_list`,
  `struct`, `map`, dense and sparse unions, run-end encoded columns and extension types (whose
  `ARROW:extension:*` keys ride in the field's `custom_metadata`). Field nodes and buffers are written in
  Arrow's pre-order with the type metadata the spec prescribes — decimal precision/scale/bitWidth, the
  list child field, a map's `entries` struct with `keysSorted` and a non-nullable key, struct and union
  child names, union mode and typeIds, the interval unit — and pyarrow 25 reads each one back with the
  right type and the right values from both the file and the stream encapsulation. A sliced utf8, binary
  or list column now rebases its offsets and writes only the bytes and child elements its own rows cover,
  instead of the prefix it shares with its parent.
- The Arrow IPC reader builds every one of those types too. It walks a batch's field nodes and buffers in
  the pre-order the spec defines, recursing into children, so `list`/`large_list`/`fixed_size_list`,
  `struct`, `map`, both unions and run-end encoding come back as the engine's own nested arrays, and
  decimal32/64/128/256, `fixed_size_binary`, `float16`, the three interval units and `null` come back as
  theirs; 64-bit offsets are narrowed to the 32-bit ones the engine stores, with a clear error above 2 GB.
  Every file pyarrow 25 writes for a type the engine can hold now reads back with pyarrow's values, in
  both encapsulations.
- The IPC reader decompresses **LZ4_FRAME and ZSTD** bodies, per buffer, including the -1 marker for a
  buffer a writer left uncompressed, in record batches and dictionary batches alike. ZSTD goes through
  the same `dlopen` of libzstd the Parquet reader uses and names the missing library rather than
  returning wrong data; LZ4 frames are decoded into one contiguous output, so linked blocks decode as
  well as independent ones. The writer still emits uncompressed bodies only.
- IPC dictionaries follow message position: a dictionary applies to the batches after it, so a stream may
  replace one part way through or extend it with a delta, while the file format — which indexes every
  dictionary in its footer — still refuses a replacement. Reading batches out of order replays the
  dictionary messages from the first.
- Three IPC reader fixes: a batch whose field nodes or buffers are not all consumed is rejected as
  malformed rather than read with the surplus ignored; a field is classified by its type before it is
  judged for having children, so an unsupported type is named for what it is; and dictionary
  materialisation no longer reads every `DictionaryBatch` in the source on the first batch read.
- The IPC reader reads the view types: `utf8_view` and `binary_view` materialise to the utf8 / binary
  layout in a CPU pass sharded over the cores, `list_view` and `large_list_view` to a list (child used as
  it is when the rows are in order, gathered with `take` otherwise). The writer writes their classic
  counterparts.
- The IPC reader reads big-endian sources, byte swapping every buffer by element width (decimal limbs
  reordered, interval parts and view headers swapped one by one); fixtures are Arrow's 1.0.0 big-endian
  integration files. The writer stays little-endian.
- The IPC reader keeps field `custom_metadata` on its schema and returns `arrow.fixed_shape_tensor` columns
  as `.extended`, round-tripping with pyarrow's FixedShapeTensorArray (`ArrowFixedShapeTensorType`); tensor
  metadata whose shape product overflows is a malformed-data error. Columns naming any other extension type
  read as their storage, as before. IPC Tensor and SparseTensor messages are refused with an error that
  names them.

Parquet on the GPU
- Nested Parquet columns reassembled from their leaves at any depth: structs (nullable, structs of
  structs, structs of strings), maps (`map<K, V>` with nullable and nested values), and lists nested in
  lists, in structs and in maps (`list<list<T>>`, `list<struct<...>>`, `struct<list<...>>`,
  `list<map<...>>`). Three levels per field from the schema, one flag kernel, one prefix sum and one scatter
  per field (`Parquet/ParquetNested.swift`). Checked value for value and type for type against
  `pyarrow.parquet.read_table` on files written by pyarrow, DuckDB and Polars
  (`Tests/Fixtures/generate_parquet_nested.py`, `ParquetNestedTests`, `python/tests/test_parquet_nested.py`).
- The Parquet reader applies the file's `ARROW:schema` metadata: timestamp time zones, durations,
  decimal32 / decimal64, fixed-size lists, string and binary dictionary (categorical) columns and
  extension types come back as their stored Arrow types, at any depth for zones, durations and decimals;
  a categorical of any other value type reads as that type, as in pyarrow; a column annotated `UNKNOWN`
  reads as the `null` type rather than an all-null `int32`. Field and schema metadata are served by
  `arrowFieldMetadata(column:)` / `arrowSchemaMetadata`, `am_parquet_field_metadata` /
  `am_parquet_schema_metadata`, and carried on `read_parquet_table`'s Table. The stored fields match the
  columns by position; a stored schema of another width is ignored, as pyarrow ignores it, and one that
  is not base64 or not a Schema message is ignored where pyarrow refuses the file
  (`ParquetArrowSchemaTests`).
- Parquet filter values: Python raises on a filter value that is not a str, bool, int or float (a
  `datetime.date` or `Decimal` used to rule out every row group without an error), and a literal of
  another kind than its column's never rules a row group or page out.
- Page-level skipping for Parquet statistics filters: with a column index and offset index in the file,
  the pages whose min/max cannot match (or that hold only nulls, by their null count as well as their
  flag, since Polars flags pages holding a NaN) are never read, decompressed or decoded; the row-group
  min/max of a column whose index shows such a flagged page do not drop the row group, since Polars
  leaves those pages out of them; a row group every page of which is ruled out is dropped, and every
  column is trimmed to the same candidate rows. The matching rows are identical with and without the
  index; `usePageIndex` / `use_page_index` / `am_parquet_set_page_index` turn it off and
  `lastReadStatistics` / `last_read_stats` / `am_parquet_last_read_stats` count the pages decoded and
  skipped (`ParquetPageIndexTests`).
- Parquet split-block bloom filters (pyarrow's `bloom_filter_options`, DuckDB's): an `==` filter drops
  the row groups whose bloom filter rules its literal out, before any page is read; `useBloomFilters` /
  `use_bloom_filters` / `am_parquet_set_bloom_filters` turn it off (`ParquetBloomFilterTests`).
- Parquet repetition levels were decoded with a 4-byte scratch buffer for the per-level ranks the kernel
  writes, so a list column with more than 4,096 level entries in one read wrote past that buffer into
  host memory (the allocation is `posix_memalign` memory wrapped for the GPU); the scratch buffer now
  has a slot per level. `test_parquet_nested.py::test_repeated_columns_past_one_allocation_page` fails
  without the fix and passes with it.
- A one-level Parquet list column read from row groups that a filter removed entirely now comes back
  empty instead of raising "a list column must have definition levels".
- Parquet `!=` filters on a `float` or `double` column never rule out a row group or page: writers leave
  NaN out of min / max, so a page of one value with a NaN in it was skipped and its NaN row lost with
  the page index on. pyarrow's filtered read still rules out such a row group; ArrowMetal returns its NaN
  rows (`test_not_equal_keeps_a_nan_hidden_in_a_constant_page`, `ParquetFilterEdgeTests`).
- A pyarrow `list<null>` column (and any `null`-typed leaf below a list or map) reads as its Arrow type,
  the null child with one slot per element (`test_null_type_below_lists_maps_and_structs`).
- `uint64` statistics are read as unsigned, and an integer filter literal above the int64 range stays
  exact: `u64 >= 2**63` used to rule out every row group (`test_uint64_literals_past_the_signed_range`).
- Python quotes a string filter value with `"` and `\` escaped, so a `;` or quote inside it is part of
  the value; a column name holding `= ! < > ;` raises.
- A restored Parquet dictionary type has `int32` indices and no ordered flag, where pyarrow keeps the
  stored index type and flag; listed under Limits in docs/PARQUET.md and tested.
- Delta Lake and Apache Iceberg tables (docs/LAKEHOUSE.md): `am.read_delta` / `am.read_iceberg` (and
  `*_table` for a pyarrow.Table), `DeltaTable` / `IcebergTable` in Swift, `am_delta_read` /
  `am_iceberg_read` in C. The Delta log (JSON commits, single and multi-part checkpoints read with the GPU
  Parquet reader) and the Iceberg metadata (v1 and v2, Avro manifest lists and manifests through a small
  CPU Avro reader with the null, deflate and snappy codecs) are resolved on the CPU; time travel, partition
  columns, Delta column mapping `none`/`name`, Iceberg columns by field id (renames, added columns, int to
  long); filters prune files by partition values and statistics and are applied to the rows. Unimplemented
  reader features (deletion vectors, column mapping `id`, Iceberg delete files, unknown features) are
  refused with an error naming them. Checked against `deltalake` 1.6.5 and pyiceberg 0.12.0
  (`LakehouseTests`, `python/tests/test_lakehouse.py`); `Benchmarks/lakehouse_bench.py` for timings.
- Lakehouse reads: a Delta empty-string partition value reads as null for every type, as the protocol
  and `deltalake` have it; string row-group pruning is byte-wise, the row filter's order, so decomposed
  strings are no longer pruned away; Iceberg data-file paths are opened as written (pyiceberg's
  `grp=x%3Dy` directories); a float32 column compares with a double literal exactly, as pyarrow does.
  Filter literals at the edges of their types (doubles past the Int64 range, huge years, non-ASCII digits,
  decimals over 38 digits) and malformed Avro manifests or Delta `partitionValues` are answers or errors,
  never a crash or a hang; a negative Delta version other than -1 (C) is an error.
- Lakehouse reads: a NaN Delta float partition is kept for `!=` (it was pruned for every comparison); a
  Delta reader protocol 3 whose `readerFeatures` is missing or not a list of strings, an Iceberg snapshot
  with neither a manifest list nor manifests, and a data file holding none of the table's columns are
  errors instead of reads.

CSV on the GPU
- A CSV reader that parses on the GPU (docs/CSV.md): a quote-aware structure scan (the RFC 4180 parser as
  a state table, run per block from every start state and prefix-composed), pyarrow's type inference
  (null, int64, bool, date32, time32, timestamp with and without a zone, float64, string, binary) from a
  sample and checked on every row while converting, and one row-major kernel converting every column.
  Options follow pyarrow's ReadOptions / ParseOptions / ConvertOptions. `CSVReader` in Swift,
  `am_csv_open` / `am_csv_read` in C, `am.read_csv` / `am.read_csv_table` in Python; differential-tested
  against `pyarrow.csv.read_csv`.
- `MetalStringArray.parse(Double.self)` / `parse(Float.self)` run on the GPU (Eisel-Lemire in integer
  arithmetic), bit-identical to the Swift initialisers they replace, which still parse the rows the GPU
  cannot decide exactly.
- CSV reader review fixes: `scan_block_bytes` of 2^32 or more no longer traps (any positive size only
  changes the speed); a fractional timestamp outside int64 nanoseconds is not inferred as timestamp[ns]
  and raises when forced, as in pyarrow; `skip_rows_after_names` skips rows without a width check and
  counts empty lines, as pyarrow does; ragged-row errors quote at most 100 bytes of the row, as pyarrow's
  do; `delimiter` equal to `quote_char` is accepted; `am_csv_batch_column_name_length` and
  `am_csv_last_error` carry names and messages that hold NUL bytes.
- CSV reader second-round fixes: a ragged row that runs to the end of the file inside an open quote is
  quoted without its last line terminator, as pyarrow quotes it; option strings (`include_columns`,
  `column_types` names, `column_names`, `null_values`, `true_values`, `false_values`) travel with their
  byte lengths (`am_csv_options.*_lengths`), so a NUL byte inside one matches as in pyarrow; a NUL
  `delimiter`, `quote_char` or `decimal_point` and a bytes path are refused, as pyarrow refuses them.

JSON on the GPU
- A newline-delimited JSON reader that parses on the GPU (docs/JSON.md): bit-mask structure passes find
  the records, one thread per record validates the grammar with RapidJSON's error texts, keys match
  fields by byte compare and GPU dictionary encoding, and strings and ISO-8601 timestamps decode as
  kernels; number text goes through `MetalStringArray.parse`. Type inference, field order, missing keys,
  nested structs and lists, `explicit_schema` and `unexpected_field_behavior` follow
  `pyarrow.json.read_json`, compared input by input in `python/tests/test_json.py`, with the documented
  differences each tested. `am.read_json` / `am.read_json_table` in Python, `JSONReader` in Swift,
  `am_json_open` / `am_json_read` in C; `Benchmarks/json_bench.py` against pyarrow, Polars, pandas and
  DuckDB.

Integrations
- DuckDB rewrite extension (docs/DUCKDB.md §4b): `duckdb-extension/src/arrowmetal_rewrite.cpp`, a C++
  optimizer extension for DuckDB 1.5.5 (the C extension API has no optimizer hook; the duckdb Python
  module exports the C++ symbols a `CPP` extension needs), built by `duckdb-extension/build_rewrite.sh`.
  It replaces an eligible aggregate of unchanged SQL - `sum`/`avg` over integers, `min`/`max` over
  integers, `DATE` and `TIMESTAMP`, `count`, with no key or one integer, `DATE`, `TIMESTAMP` or `VARCHAR`
  key, over a table or Parquet scan - with `ARROWMETAL_AGGREGATE`: a parallel sink into pooled,
  page-aligned slabs imported into ArrowMetal once, then a fused aggregate, a fused dense group-by or the
  hash group-by, with ungrouped and narrow-key plans streamed to the GPU in blocks while DuckDB scans.
  Answers are DuckDB's exactly (`HUGEINT` sums through 32-bit halves, `avg` with DuckDB's own finalizer
  arithmetic, NULL groups, empty inputs), checked by `python/tests/test_duckdb_rewrite.py` with the
  rewrite off and forced. `SET arrowmetal_rewrite = 'auto'` rewrites only at or above the router's
  crossover and the shape class's measured floor (`Benchmarks/duckdb_rewrite_bench.py`, results in
  `Benchmarks/results/duckdb_rewrite_2026-09-24.csv`, a quiet run that gives the floors first fitted to
  `Benchmarks/results/duckdb_rewrite_2026-09-23_provisional.csv`); `'off'` and `'force'`
  too; `arrowmetal_rewrites()` and `EXPLAIN` show what happened. Python: `am.duckdb_connect()`,
  `am.duckdb_rewrites(con)`, `am.duckdb_is_rewritten(con, sql)`. In `auto` an ungrouped query is
  rewritten only with three or more of `sum`/`min`/`max`/`avg`, from 50M rows; a `GROUP BY` with no
  aggregates is rewritten like any other group-by. Where DuckDB would have run the group-by as its
  `PERFECT_HASH_GROUP_BY`, a key past the table its planning-time statistics sized (a prepared statement
  run after out-of-range keys were inserted) raises DuckDB's own error, as it does with the rewrite off.
- Polars engine (docs/POLARS.md, tier 4): `lf.collect(engine=am.MetalEngine())` translates the
  subtrees of Polars' optimised plan that read in-memory frames -- filters, projections, slices,
  sorts, group-bys, aggregates, inner/left/semi/anti joins and `unique`, over a documented set of
  expressions and dtypes -- into ArrowMetal
  plans and runs them on the GPU through Polars' post-optimisation callback, leaving every other node
  to Polars; `engine.last_report` says what ran where and why. Results are Polars' own (float total
  order, `is_in` matching NaN, Kleene logic, Polars' aggregate dtypes and empty-group answers, Float32
  arithmetic without subnormal flushing, division by a literal as Polars' reciprocal multiply, a float
  multiply by -1 as Polars' negation, NaN sign bits included), checked by `python/tests/test_polars_engine.py` against Polars across sizes,
  null ratios, dtypes and chunked and sliced frames. By default it takes the shapes the
  benchmark (`Benchmarks/polars_engine_bench.py`, `Benchmarks/results/polars_engine_bench_2026-09-24.csv`)
  measured ahead of both Polars engines -- full sorts from 1M rows, 10M with a helper key -- and
  `shapes="all"` takes everything it can translate. Imports of Polars columns are
  cached by buffer address across queries. A float literal of magnitude 2^63 or more runs on Metal like
  any other literal.
- `import arrowmetal` still imports none of the bridges, the Polars engine and the DuckDB rewrite
  helpers included; each loads on first use.

Fixed
- A String `filter` or `take` no longer copies the bytes under a null slot over the next kept row:
  `str_gather_bytes` copied each source row's own byte length while the output offsets gave a null row
  length 0, so a null that held bytes (valid Arrow; Polars exports them) turned "banana" into "xanana".
  The kernel now copies the output slot's width. Found by the Polars engine's differential suite.
- A Boolean column carried through the plan's sort keeps its null count. `take` computes its result's
  null count when the batch flushes, and every result derived from it before then (the Boolean repack,
  any element-wise kernel) copied the count early and kept 0 over a bitmap with nulls; such results now
  count their own nulls at the flush, as do element-wise results of a pending `filter`. Found by the
  Polars engine's differential suite.
- A plan whose filter or projection only carries a column the expression compiler does not read (a
  `date32`, a list) runs: the compiler bound every column of the batch as a kernel input and refused
  that one. Only the columns the query reads are bound now. Found by the Polars engine's
  differential suite.
- A String sort with a null and a row of 8 bytes or more returns the right rows inside a batch (every
  plan sort): with two or more prefix passes the index array is a `take` of the passes, and the null
  partition read it on the CPU before the GPU had written it, returning wrong rows and once a bus
  error. The partition now runs on the GPU, in the sort's own prefix keys, so there is no CPU read to
  wait for (see Core). Found by the Polars engine's differential suite.
- The DuckDB rewrite extension refuses an unrecognised `arrowmetal_rewrite` value at the `SET`
  (`'on'`, `'true'`, `' force'` with a space, `NULL`), with an error naming the accepted values: `'auto'`,
  `'off'` (also `'false'` or `'0'`) and `'force'`, in any letter case. It used to take such a value as
  `'auto'` silently. docs/DUCKDB.md §4b also records the one known difference from DuckDB's perfect-hash
  error, the group number an 8-bit key below the planned minimum reports, and that a key exactly one
  below it is filed by DuckDB under the NULL group and by the rewrite under the key.
- `am.scan_ipc(...)` (and every stream with no explicit projection) no longer replaces the second of two
  same-named columns with a copy of the first: the default projection looked each column up by name.
  Such a batch now stays positional; batches with unique names take the fused path as before. Found
  while reviewing the IPC reader.
- A float literal whose value is 2^63 or more in magnitude no longer ends the host process: the fused
  expression compiler converted every float literal to Int64 even for float targets, and `Int64(Double)`
  traps outside its range. Float targets no longer compute the integer; an integer-typed float literal that
  does not fit 64 bits is an `ExprError` naming it. Found while reviewing the Polars engine.
- Parquet row-group and page-index filters on string and binary columns compare the statistics as
  Parquet orders them, by unsigned bytes, with a string literal taken as its UTF-8 bytes. They used
  Swift's `String` order (Unicode canonical equivalence), so a filter on non-ASCII strings could skip a
  row group or page holding matches (`Z`, `Å` spelled `A` + ring, `e` + combining accent). A decimal
  column stored as INT32 / INT64 no longer compares its unscaled statistics with the literal (a filter
  `< 200` skipped a row group holding 123.45). Regression tests against pyarrow's filtered reads in
  `test_parquet_nested.py`, one also checking an int64 column against double literals near 2^53.
- Delta and Iceberg filters take string and binary literals holding `;`, `"`, `\` and operator
  characters: Python writes them double-quoted with `\"` and `\\` escapes, the grammar the Parquet
  filter text already reads, instead of refusing them. An int64 column's double literal of 2^53 or more
  now prunes row groups too, compared exactly. Tested against deltalake and pyiceberg.
- `sink_ipc` and `sort_to_ipc` write an `arrow.fixed_shape_tensor` column (any extension column) with its
  `ARROW:extension:*` keys, as `ArrowIPCWriter` does; pyarrow reads it back as a `FixedShapeTensorArray`
  instead of its `fixed_size_list` storage.
- docs/JSON.md said the JSON reader parses floats on the CPU; they parse on the GPU (Eisel-Lemire, CPU
  only for the values it cannot decide exactly), which `testFloatColumnsParseOnTheGPU` checks.

Quality
- The crossover table (docs/CROSSOVER.md, `Benchmarks/crossover.py`, `arrowmetal-bench crossover`): a size sweep of
  the matrix from a thousand rows to fifty million over six families, and the GPU kernel timed against the
  single-core loop the router runs, so the row count from which the GPU path is ahead is
  stated per operation instead of bracketed. Measured 2026-09-17 and refitted from the 2026-09-24 `router_check`
  run (Core, above).

## 0.1.0
Everything below is in 0.1.0, the first public release.

Core
- Metal shared-memory Arrow buffers (page aligned, pooled) and primitive/boolean arrays.
- Kernels: sum/min/max/mean, compare, add/sub/mul/div (vectorised, defined integer division by zero),
  filter (one command buffer, GPU scan) and fused filter(where:), take, cast, slice, boolean and/or/not/count/any/all.
- Float64 compare/min/max/filter/take/slice on the GPU via order-preserving bit patterns; NaN semantics.
- GroupBy over dense integer keys: count, sum, mean, min, max (privatised and device-atomic paths), plus a
  sort-based segmented path with no atomics — sumDouble/meanDouble/sumFloatAsDouble/meanFloat and
  min64/max64 — which covers the Float64 and 64-bit min/max cases 32-bit atomics cannot express.
- The key-value-to-dense-id mapping reads an integer key column as the type it is rather than widening it
  to int64 first, and its three dispatches share one command buffer; `hash_mean` reuses the counts the
  accumulation already produced and divides on the GPU, and `hash_sum` returns the accumulator's own
  buffer with a GPU-built validity bitmap instead of a host loop. Same ids, same answers to the bit;
  `sum` by int32 key at 50M rows and a thousand groups went 8.75 -> 4.81 ms and `mean` 9.78 -> 4.80 in
  the A/B run recorded in docs/TO_IMPROVE.md; the published matrix reads 4.89 and 4.91 ms for those cells.
- MetalRecordBatch with filter/take/slice/selecting; struct (+s) C Data import/export; ArrowArrayStream import.
- Batched execution (`MetalContext.batch { }`) and its non-blocking form: `batchAsync` (Swift `async`
  and completion-handler), with `MetalArray.sumAsync`/`meanAsync` for scalars, so the calling thread is
  free while the GPU works.
- Arrow C Data Interface and C Device Data Interface (ARROW_DEVICE_METAL) import and export.

Strings and sorting
- `MetalStringArray` (utf8): byte/char length, equals/starts_with/ends_with/contains, MurmurHash3, GPU filter/take,
  GPU dictionary encoding (hash, argsort, byte-comparing boundaries, rank scan and gather; collisions detected
  and re-hashed, with the host path as the final fallback); import/export through the C Data Interface
  (large_utf8 narrowed on import).
- GPU LSD radix sort: `argsort`, `sorted`, `MetalRecordBatch.sorted(by:)`; stable, nulls last by default
  (`null_placement` puts them at either end), IEEE total order.
  The nulls are partitioned out before the sort rather than lifted out of the permutation afterwards, and
  `sorted()` rebuilds the values from the sort's own keys instead of gathering them through it.
- `topK` for any k: a GPU radix select (digit histogram over the order-preserving key, one compaction pass
  keeping only the rows that can still win, a refinement round, then a bitonic or radix ordering) reads the
  column twice whatever k is, and matches the full sort index for index. The per-threadgroup selection
  (threshold plus a bitonic compaction in threadgroup memory) still serves small inputs at k <= 1024, and
  the sort covers k near n and the case where fewer than k rows are non-null.
- `kthElement(k, largest:)`: the exact k-th smallest or largest value, by the same selection with the winners
  counted but never written. `quantile` and `approximateMedian` run on it instead of a full sort.

Temporal, binary and dictionary types
- `MetalTemporalArray`: date32/date64, time32/time64, timestamp (unit + optional timezone) and duration,
  forwarding compare/filter/take/slice/min/max/sort/argsort to the int32 or int64 array underneath.
- GPU calendar fields in UTC (`year`, `month`, `day`, `dayOfWeek`, `hour`, `minute`, `second`), plus
  `toDate32()` and `castUnit(to:)`; civil-from-days arithmetic, correct for negative epochs.
- `binary` and `large_binary` share the utf8 layout (`MetalStringArray.isBinary`, exported as "z").
- Dictionary-encoded arrays import as int32 codes plus a value array; selection runs on the codes,
  `decode()` materialises with `take`, and export writes `schema.dictionary` / `array.dictionary`.
- C ABI: `am_temporal_extract`, `am_temporal_cast_unit`, `am_dictionary_decode`; Python `year()` ...
  `second()`, `cast_unit()`, `decode()` and temporal/binary/dictionary types on `MetalArray.type`.

Execution model
- `MetalContext.batch { }`: one command buffer per chain; kernels read lengths from device buffers so pending
  filter results chain without a CPU sync; pool parks buffers while a batch is open.
- Software IEEE-754 Float64 on the GPU: `add`/`sub`/`mul`/`div` are correctly rounded and bit-exact
  against Swift's `Double` (`DoubleMathTests`); `sum` uses the same adder but reassociates over
  threadgroups, so it is checked to a tolerance rather than bit for bit.

Numerics
- Checked arithmetic: `add_checked` … `power_checked`, `negate`/`abs`/`sqrt`/`ln`/`log10`/`log2`/`log1p`,
  the checked shifts, `logb_checked`, and checked `cumulative_sum`/`cumulative_prod`/`pairwise_diff`.
  Each is the unchecked kernel plus a read-only check pass in the same command buffer, so the values are
  bit-identical and the cost is one GPU round trip; a failure names the Arrow message and the first row.
- Trigonometry: the twelve trigonometric and hyperbolic functions, their seven `_checked` twins and
  `atan2` — Metal's library functions for float32 (hyperbolics rewritten from well-conditioned
  identities), a software binary64 implementation for float64. Measured within 5 ulp of the host libm
  over 1,000,003 random arguments per function (float64 worst 5, `tan`; float32 worst 4 — `TrigTests`).
  Above \|x\| ≈ 5e13 the argument reduction degrades in step with the argument's own ulp (7 ulp measured
  at 5e13) and \|x\| ≥ 2^62 returns NaN — the one documented difference from libm.
- The remaining element-wise math: `expm1`, `log1p`, `logb`, `hypot`, `round_to_multiple`, `round_binary`
  and `round` with all ten Arrow round modes and any `ndigits`.
- Float64 `sqrt`/`exp`/`ln`/`log2`/`log10`/`power` (and their `_checked` twins) in real software
  binary64, not a `float` evaluation widened back: `sqrt` is correctly rounded — bit-identical to
  Foundation over 10^6 random bit patterns plus the extremes — and the rest measure 1 ulp over 10^6
  inputs each across the whole domain, against a 2-ulp bound the tests assert.
  `power` on a float64 column is new; it used to raise. The trade is throughput, stated in
  `docs/BENCHMARKS.md`: a binary64 logarithm costs about 25x what the seven-digit one did.
- Software binary64 arithmetic made faster without losing a bit: `clz` normalisation instead of shift
  loops, four 32x32 partial products instead of an emulated 64x64, and a Newton reciprocal with an exact
  128-bit remainder correction instead of a 57-step restoring division. Float64 `add` and `multiply`
  now run at about 390 GB/s at 50M rows, the fastest these single-pass float64 rows reach, and `divide` within 15% of it
  (331 GB/s) — docs/DESIGN.md.
- Float classification (`is_nan`, `is_finite`, `is_inf`) as raw bit-pattern tests, and the boolean
  operators the bitmap family lacked: `xor`, `and_not`, `and_not_kleene`.
- Statistical aggregates `skew`, `kurtosis` and `tdigest` (GPU sort, host centroid merge), with grouped
  forms of all three.

Grouped aggregation and windows
- `GroupByKeys`: group-by over arbitrary key columns — sparse or negative integers, floats (with
  `-0.0 == 0.0` and one NaN group), booleans, temporal values, utf8, binary, dictionary and decimal, and
  several columns folded pairwise into an injective composite. A range path (mark, scan, rank) for narrow
  integer-like columns and the dictionary-encode sort path for everything else.
- All 24 Arrow `hash_*` names against those ids: the fused `hash_min_max`, `hash_count_all`,
  `hash_first`/`hash_last`/`hash_first_last`, `hash_one`, `hash_list`, `hash_distinct`,
  `hash_approximate_median` and `hash_quantile` (exact, from a segmented sort), `hash_product`,
  `hash_variance`/`hash_stddev`, `hash_skew`/`hash_kurtosis`, `hash_tdigest` and `hash_pivot_wider`.
- `hash_count_distinct` is a GPU hash **set** over the (key, value) pair — one insert pass over the rows,
  then a histogram over the group ids of the occupied slots — instead of a dictionary encoding, a packed
  int64 column and a `unique()` over it. 7.1 ms at 10M rows and 41.8 ms at 50M for a thousand groups,
  and 7.3 ms at 10M for a hundred thousand — 60.7 ms at 50M rows and ten million groups is the worst
  case (docs/TO_IMPROVE.md).
- Several integer key columns whose ranges multiply out to at most 2^24 (and at most the row count) are
  packed into one key in a single pass instead of folded pairwise through a range encoding each. The
  dense ids are the fold's own, value for value, so the group order is unchanged.
- Window and ordering functions: `rank`, `dense_rank`, `row_number`, `rank_quantile`, `rank_normal`,
  `winsorize`, `shift`, rolling `sum`/`mean`/`min`/`max`, `cumulative_prod`/`cumulative_mean`,
  `pairwise_diff`, multi-column `lexsort_indices`, `partition_nth_indices`, `inverse_permutation`,
  `scatter`, `unique`, `value_counts`, `count_all`, `true_unless_null`, `first_last` and `random`
  (Philox4x32-10, seed-only stream).

Strings and Unicode
- The `utf8_is_*` predicate family plus `ascii_is_printable`, `ascii_is_title` and `string_is_ascii`. Each
  answers every row on the GPU and re-decides on the host only the rows carrying a byte >= 0x80, so an
  all-ASCII column never leaves the device.
- Case and layout transforms: `ascii_title`, `utf8_capitalize`, `utf8_title`, `utf8_swapcase`,
  `utf8_center`, `utf8_zero_fill`, `utf8_replace_slice`, `binary_replace_slice`, the `utf8_trim*` family
  against the full Unicode whitespace class, and `utf8_normalize` (NFC/NFKC/NFD/NFKD, host-side).
- `extract_regex_span`, `binary_join` over `list<utf8>`, and string/binary value sets for `is_in` and
  `index_in` through the GPU string hash table.

Temporal, timezones and the rest of the type matrix
- `week` with all its `WeekOptions`, `day_of_week` with `DayOfWeekOptions`, `us_week`, `us_year`,
  `iso_calendar`, `year_month_day`, `subsecond`, and every `*_between` difference from `years_between`
  down to `nanoseconds_between`.
- The three interval layouts (`tiM`, `tiD`, `tin`) with `add_interval` and the three interval-valued
  differences; `assume_timezone`, `local_timestamp` and `is_dst` on the host, where the IANA database is.
- `null`, `float16`, `decimal32`/`decimal64` (GPU widening to decimal128 and narrowing back),
  `fixed_size_binary`, `list_view`/`large_list_view` import, `map` with `map_lookup`, `list_slice`,
  `list_parent_indices`, run-end encoding and extension types.
- Conditional transforms: `case_when`, `choose`, `replace_with_mask`, `fill_null_forward`/`_backward`,
  `indices_nonzero`, `make_struct`, `pivot_wider`, and a 64-bit element-wise `hash64` (`am_hash64`, plus
  an FNV-1a form for `fixed_size_binary`) — an ArrowMetal extension, not one of the 307 Arrow names.

Arrow function coverage
- `arrowmetal.functions`: a registry with one entry per Arrow v25 compute function name — all 307, the
  283 in the C++ docs plus the 24 `hash_*` — each carrying its status, Swift file, ArrowMetal call, note,
  an executable call adapter under Arrow's own option names and a `pyarrow.compute` oracle. `list_functions()`
  and `call_function()` mirror pyarrow's introspection API.
- `docs/ARROW_FUNCTIONS.md`, generated from that registry, is the by-name coverage page: 283 gpu, 17 cpu,
  7 partial, 0 missing, 0 pending — all 307 names.

Fused expression compiler and lazy query engine
- Expression compiler (`Sources/ArrowMetal/Expr`, docs/EXPR.md): a whole Arrow compute expression — arithmetic,
  comparisons, null logic, casts, string predicates — lowered to one runtime-generated MSL kernel, so the
  inputs are read once and the outputs written once; `batch.query(query().filter(...).sum(...))` in Swift,
  `am.query(table, am.filter(pred).sum(am.col("x")))` in Python. Filter + aggregate, project and dense-key
  group-by fuse into one dispatch; a five-operator expression at 50M rows goes from five kernels to one.
- Lazy query engine (`Sources/ArrowMetal/Engine`, docs/ENGINE.md): `am.scan(table).filter().group_by().agg()
  .sort().limit().collect()` and the Swift `LazyFrame`; an optimizer (predicate pushdown, projection pruning,
  filter fusion, constant folding, expression CSE, join type-check, `explain()`), inner/left/right/outer/
  semi/anti joins on one or several keys incl. utf8, `join_asof` with by-keys and tolerance, window
  functions, `unique`, `explode`, `concat`; the plan runs inside one Metal command buffer. A JSON plan
  grammar over the C ABI (`am_plan_source_create`, `am_plan_run`) for other front ends.

Parquet on the GPU
- A Parquet reader whose column data stays off the CPU for the encodings and codecs listed below
  (docs/PARQUET.md): the host parses only
  the Thrift footer and page headers; decompression (Snappy, LZ4, LZ4_RAW), definition levels, RLE /
  dictionary indices, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT
  decode as Metal kernels straight into shared-memory Arrow arrays. ZSTD/GZIP/BROTLI pages decompress on
  the host. Row-group and column selection, nested lists; a small host-side writer for round trips.
  `am.read_parquet(path)` in Python, `ParquetReader` in Swift.

Out-of-core streaming
- A streaming executor for datasets larger than memory (docs/STREAMING.md): Arrow IPC files/directories
  (parallel readers with readahead and backpressure) or any Arrow C Stream flow through the GPU one
  record batch at a time; filter/project to a sink, sum/count/min/max/mean/variance, group-by with the
  state resident on the GPU, top-k, sort with a bounded k-way merge, broadcast and grace hash joins,
  a HyperLogLog `count_distinct_approx` (0.0073 % error on 570M rows) and a t-digest quantile. On a
  30.21 GB IPC directory: filter + sum in 0.53 s (ties Polars' 0.515), the approximate count-distinct
  7.2x faster than Polars (0.532 s against 3.825) on 8.8 GB of peak RSS against Polars' 17.0; top-k,
  sort + limit and joins are rows where Polars and DuckDB are ahead, and §9 says so.

Integrations
- Polars (docs/POLARS.md): a zero-copy bridge with `.arrowmetal` namespaces on Series/DataFrame/LazyFrame,
  a Rust expression plugin (`polars-plugin/`) that runs inside a lazy plan, and a streaming hand-off.
- DuckDB (docs/DUCKDB.md): a Python bridge that is copy-free where DuckDB returns one chunk and
  assembles the DataChunks into one buffer otherwise (`duckdb_aggregate`, `duckdb_group_by`, streaming
  `duckdb_batches`) and a loadable C-API extension (`duckdb-extension/`) exposing seven kernels as SQL
  functions; its answers are checked against DuckDB's by the 11 `@extension` tests in
  `python/tests/test_duckdb.py`, which run once `duckdb-extension/build.sh` has built it, and it is not
  yet a speedup (2048-row vectors).
- pandas (docs/PANDAS.md): an `.am` accessor on Series/DataFrame, and an opt-in accel mode that patches a
  documented set of pandas methods, routes to the GPU only when dtype, size and arguments qualify, and
  restores the originals exactly on `uninstall()`.
- `import arrowmetal` imports none of the three; each bridge loads on first use through one chained
  PEP 562 hook (`_LAZY_HOOKS`).
- The public C header compiles as C, which `test_the_public_c_header_compiles` now holds it to (a
  typedef/function name clash, `am_plan_source`, was a redefinition in both C and C++ and blocked every
  C consumer including the DuckDB extension until the review caught it).

Bindings
- libArrowMetalC C ABI (include/arrowmetal.h) and python/arrowmetal ctypes package (Arrow PyCapsule protocol).
- Four language bindings over that ABI, each with its own suite: `rust/` (`arrowmetal` + `arrowmetal-sys`,
  48 tests and 4 `no_run` doc-tests, docs/RUST.md), `go/arrowmetal` (45 test functions and one runnable example, docs/GO.md),
  `node/` (N-API addon, 62 tests, docs/TYPESCRIPT.md) and `r/arrowmetal` (266 testthat expectations over
  the 34 header entry points it wraps, docs/R.md).
- `python/build_wheel.sh` packages that ctypes package as a macOS arm64 wheel with the dylib bundled in
  `arrowmetal/_lib/`, so an install needs no Swift toolchain; extras `polars`, `duckdb`, `pandas`, `test`.
  The publication steps are in docs/RELEASE.md (step 4 is the PyPI upload).

Fixed
- `GroupByKeys._agg` in the Python package took the device handle of a temporary `MetalArray` that was
  released before the C call read it, segfaulting every grouped aggregate whose values arrived as a
  pyarrow array rather than a `MetalArray`.
- `tdigest` built its digest by walking every value on the host. That walk never merged anything: the
  weight limit is scaled by the weight seen so far rather than by the column's final weight, and the k1
  scale function's inverse is bounded by 1, so every centroid holds exactly one value at any
  compression. The digest of a sorted column is that column, so the quantile is read out of it directly
  and the nulls are compacted away before the sort. Same answer to the last bit, 653 ms -> 29 ms at 10M
  rows.
- `list_value_length` ran at 70 GB/s: one thread per row read every offset twice and stored four bytes at
  a time. Eight rows per thread through vector loads and stores, 1.05 ms -> 0.35 ms at 10M rows.
- `sorted()` was `take(argsort())`, and the gather was most of what it cost above the sort. The radix
  sort's own keys are an order-preserving map of the values that is a bijection except on -0.0 and NaN,
  so the sorted values are inverted straight out of the sorted keys — and the sort then drops the
  row-number payload it only carried for the gather. A column that does hold a -0.0 or a NaN copies back
  only the runs they occupy. `sort float64` 9.585 -> 6.503 ms at 10M rows and 50.281 -> 31.948 ms at 50M;
  `sort int64` 9.390 -> 6.142 and 49.409 -> 30.626. The Python `MetalArray.sort` reaches it through the new
  `am_sort_ex`; it used to be `take(argsort())` in the ctypes package and never called this path, and
  it keeps returning the input's type, a dictionary column included.
- Sorting a column with a validity bitmap lifted the nulls out of the finished permutation on the *host*:
  three passes over the whole index array and a sort of the null row numbers, which cost an order of
  magnitude more than the GPU sort it followed. A stable three-way partition (values, NaNs, nulls) now
  runs before the sort instead, so the nulls never enter it and keep their input order by construction,
  and the passes are planned around the value block rather than the column. `sort float64` with 10%
  nulls 139.745 -> 6.837 ms at 10M rows and 725.935 -> 33.669 ms at 50M; with 50% nulls at 50M,
  3,436.130 -> 22.879 ms. (Every figure in these two bullets and in the matching section of
  docs/TO_IMPROVE.md comes from one set of runs, recorded with the scripts that produced it: the 10% rows
  and the plain sorts from the matrix-conditions harness, the 50% row from the shape sweep. TO_IMPROVE.md
  names the file each one is in.)
- `partition_nth_indices` split the column around the selected key with three `compare` + `filter`
  compactions and a concatenation: seven command buffers, and two of its steps ran on the host — the row
  numbers it compacted were filled by a CPU loop and the output was allocated zeroed, a write and a
  memset over 40 MB at 10M rows. One stable counting sort over five buckets in a single command buffer
  instead, 5.13 ms -> 3.02 ms at 10M rows and 19.8 ms -> 12.3 ms at 50M.
- Found by the pre-release review pass, each with a regression test:
  - Expression compiler: an untyped literal that did not fit the other operand was truncated to it
    (`int8 > 200` was true for every row, `uint8 == -1` matched 255); a float literal against an integer
    column was truncated to an integer. Both now widen the pair, also in `if_else`/`fill_null`/`coalesce`/`is_in`.
  - Optimizer: constant folding absorbed a literal into the null-propagating `and`/`or` (only the Kleene
    forms may); `if_else(c, a, a)` dropped the condition's nulls; folding `Int64.min / -1` and
    `abs(Int64.min)` trapped the process; expression CSE deduplicated `select` outputs by name;
    `join_reorder` permuted rows where the order is observable (now only below a sort, a reduction or a
    group-by). `am_plan_explain`/`am_plan_run` leaked autoreleased objects when called from Python.
  - Parquet: nine ways a corrupt file could hang, trap or read out of bounds (unbounded BYTE_ARRAY
    lengths, varint overflow traps, unbounded Thrift nesting, unchecked schema cursors, negative offsets
    and sizes in footer and page headers, oversized dictionaries and FLBA lengths) now error; an explicit
    empty projection returned every column. A projection naming a column twice (and a file with two
    columns of one name) lost one of them, because the Python read returned a plain dict; it now returns
    a positional `ColumnSet`. A dictionary-encoded column — what `read_parquet` returns by default —
    was refused by every reduction, arithmetic, comparison, cast and sort entry point, so the documented
    `read_parquet(p)["price"].sum()` raised; those entry points now decode the codes on the way in. The
    argument-validation paths returned 2 without setting the error string, so `am_last_error()` handed
    the caller an unrelated earlier failure; every non-zero return now names the function and the
    argument, and a filter string `selected_row_groups` could not parse is reported instead of dropped.
  - Kernels: `lexsort` ignored `null_placement` on a utf8/binary key; the regex pre-filter claimed a
    literal no-match for three pattern shapes; `partition_nth_indices` left a NaN behind when nulls
    moved to the front.
  - Integrations: an unknown column name in the DuckDB streaming helpers silently used the last column;
    a Polars aggregate alias equal to a key replaced the keys; `df.am.query` lifted every column of the
    frame; `zero_copy_report` failed on a Polars DataFrame; `count` over an empty DuckDB stream was
    None; numpy scalars and strings were refused by `arrow_table`.
  - The public C header declared `am_plan_source` as both a typedef and a function; no C consumer
    (including the DuckDB extension) could compile it.
  - Polars tier-2 plugin (its tests had only ever skipped, because nobody had built the Rust
    library): the scalar operand of `.add/.sub/.mul/.truediv` crossed as an `f64` and was narrowed
    with Rust `as`, which saturates and truncates instead of refusing — `add(1000)` on an Int8
    column silently became `add(127)`, `add(-1)` on a UInt8 one a no-op, `add(1.5)` on Int64
    `add(1)`, and any integer past 2^53 lost its low bits (`add(2**60 + 1)` added `2**60`). The
    operand now travels exactly and is range-checked against the column dtype, which is what the
    tier-1 bridge's `struct.pack` does.

Quality
- A CPU oracle behind every kernel test — `Sources/ArrowMetal/CPUReference.swift`, a hand-computed
  vector, or a pyarrow 25.0.1 answer pinned as a literal; 769 XCTest cases in 61 files, run in release
  (all 769 executed, 7 skipped, in the last full run), including a scenario
  matrix over every type, null density, size and sliced input; concurrency and pool tests (docs/TESTING.md).
  CI on GitHub's hosted Apple silicon runs the suite in debug and release, but its GPU is virtual, so the
  GPU tests skip there and only the build, interop and CPU paths are proved (CONTRIBUTING.md).
- `python/tests/test_functions.py` executes the Arrow-name registry: every runnable row is called through
  `call_function` and compared to `pyarrow.compute`, with a second input in a different Arrow type family
  for the rows whose claim spans several, and float tolerances recorded per row in `functions.TOLERANCE`.
  It found that `binary_length`, `binary_repeat` and `binary_reverse` refuse a `binary` column — all
  three now accept `binary` and `large_binary`.
- Differential matrix against `pyarrow.compute` (docs/EVALUATION.md): 39,069 cases per run over 45 column types, 0 unclassified
  divergences. Fixed from its findings: stable null order in argsort and top_k, the -0.0 tie in the sort
  keys (top_k included, which had its own key mapping), NaN kept at the end of a descending sort, float32
  sums in software double, unsigned group-by sums, exact float32 comparison, float32 `sign`/`ceil`/`floor`/
  `trunc`/`round` and element-wise `min`/`max` on subnormals and signed zeros.
- Benchmarks: Swift vs all-core CPU vs Accelerate; Polars/pyarrow/pandas; ArrowMetal from Python in-process; latency mode.
- `Benchmarks/full_matrix.py` measures every CPU library twice: the plain eager idiom and the most parallel idiom
  that library has for the same answer (`polars-lazy` through `pl.LazyFrame` on the in-memory or streaming engine,
  `pyarrow-threaded` through an Acero plan over one record batch per hardware thread), because the eager idioms use
  about one core on the element-wise and reduction rows whatever the pool size. `--verify` asserts the two answer
  the same within 1e-9 relative, reporting the comparisons deliberately skipped (t-digest's partition-dependent
  sketch, pyarrow's threaded grouped `list`) separately; `--cores` and `full_matrix_<date>_cores.txt` report
  cpu_ms/wall_ms per idiom; "fastest CPU" in the report is the best of every idiom, named.
- 2026-09-07: the published baseline is now that parallel one (`Benchmarks/results/full_matrix_2026-09-07-parallel.csv`,
  cores per idiom in `full_matrix_2026-09-07-parallel_cores.txt`: Polars lazy a median of 11.5 cores, pyarrow through
  Acero 11.1, the eager idioms 1.0 on most families). Of 339 measured rows: **145 at or above 3x, 102 between 1x and
  3x, 77 where the fastest CPU idiom is ahead, 15 with no CPU equivalent** — against the eager idioms alone the same
  build read 247 / 62 / 15 / 15, and that CSV (`full_matrix_2026-09-07.csv`) is kept. Ten ArrowMetal rows a
  regression check flagged were re-measured on a quieter machine and eight spliced in place, each saying so in its
  `note`. docs/BENCHMARKS_MATRIX.md, docs/BENCHMARKS.md, docs/TO_IMPROVE.md and the README are written against the
  parallel baseline; the 77 rows to improve are grouped by measured cause in docs/TO_IMPROVE.md.
- A review pass before release over the integrations, the engine and expression compiler, the GPU kernels,
  the C ABI and the Parquet reader: every finding carries a
  regression test; the fixes are the "Fixed" bullets above and the entries in docs/EVALUATION.md.
