<!-- kind: reference -->
# Measured costs

Reference measurements of runtime throughput, peak memory, and asymptotic scaling across rheon's models, execution modes, and streaming operators. Each benchmark records its measurement date, hardware, workload, and reproduction command. Contributor-facing complexity declarations and automated scaling checks sit in the final section.

For explanations of what drives these numbers and how to tune a slow or memory-heavy pipeline, see [Where the time and memory go](explanation/where-the-time-and-memory-go.md).

| section | read it when | subsections |
|---|---|---|
| [How the numbers are made](#how-the-numbers-are-made) | you want the hardware, memory metric, profiling commands, and scripts that reproduce these benchmarks | |
| [The current figures](#the-current-figures) | you want measured throughput per model, bank overhead, query vs. eager speed, thread scaling, peak memory, or window-operator timings | [each model](#rows-a-second-for-each-model) · [the bank's work](#the-banks-work-around-a-row) · [the query](#a-query-against-the-eager-bank) · [`predict`](#serving-against-learning) · [threads](#rows-a-second-at-each-thread-count) · [peak memory](#peak-memory-of-each-way-of-running-a-bank) · [the command line's memory](#peak-memory-of-the-command-line) · [Polars' rolling](#polars-rolling-windows-against-a-specs-groups) · [window operators](#what-a-window-operator-costs) |
| [Turning off expensive calculations](#turning-off-expensive-calculations-when-you-do-not-need-them) | you want per-model and bank-level knobs that skip heavy solves, factorizations, quadrature, or diagnostics when you do not need them | [model-specific knobs](#model-specific-compute-knobs) · [bank-level knobs](#bank-level-diagnostic-and-serving-knobs) |
| [How cost grows with size](#how-cost-grows-with-size) | you want per-row work and state growth across features, targets, groups, specs, windows, and history, plus the tests enforcing each bound | [how a cell is measured](#how-a-cell-is-measured) · [the table](#the-table) · [specs on one stream](#specs-on-one-stream) · [what the table holds](#what-the-table-holds) |

## How the numbers are made

**Read every measurement as of its recorded date and environment.** Every release re-measures [Rows a second for each model](#rows-a-second-for-each-model). All other benchmarks were measured once on their stated dates. One benchmark cannot be re-run from the repository: [The bank's work around a row](#the-banks-work-around-a-row) used a standalone Rust harness that was not committed.

**Unless noted otherwise, every benchmark ran on an Apple M4 Pro (10 performance cores and 4 efficiency cores) using a single-process release build (`thin` LTO, `codegen-units = 1`).** Because other jobs often shared the host, each benchmark logs its system load average. Three groups depart from this setup and state so in place: scaling ratios use a debug build, instruction counts run on Linux CI runners, and multi-spec thread timings omit LTO.

**Memory figures report peak physical memory footprint, rather than resident set size (RSS), unless stated otherwise.** `scripts/memory_bench.py` reads the "peak memory footprint" printed by `/usr/bin/time -l`, so its Python cases run on macOS only. Its `cli` cases (for the command line) run on Linux and Windows, reporting platform peak RSS or working set.

RSS misstates a model bank's true memory usage when Polars memory-maps local Parquet files. That happened in py-polars 1.x and in the `2026-09-02` command-line build, where clean mapped file pages inflated RSS even though the OS reclaims them at zero cost:

- On `2026-09-02`, command-line RSS grew from `1.37` GB at 3M rows to `2.26` GB at 6M rows, while peak memory footprint stayed flat at `0.75` GB.
- On `2026-11-09`, scanning a 481 MiB file across four threads peaked at `540` MiB RSS on py-polars `1.37.0` and `523` MiB on `1.44.2`, while peak memory footprint was only `59` and `40` MiB.
- py-polars `2.0.0` stopped memory-mapping local Parquet files, dropping that same scan's peak RSS to `59` MiB.

The window-operator table reads RSS directly, so compare its rows only with one another.

Reproduce the core and per-model benchmarks from the repository root:

```sh
# The pure core, no Polars anywhere: EwRidge::step in a loop
cargo run --release -p rheon-core --example core_bench

# Rls::step alone, and EwRidge::step with the blocked Gram update
cargo run --release -p rheon-core --example rls_bench
cargo run --release -p rheon-core --example gram_block_bench

# The bank through Python, with the time of each part of a chunk on stderr
RHEON_TIMING=1 uv run python scripts/benchmark.py
```

Additional benchmark commands cover threading, memory, windows, and specific models:

| command | what it measures |
|---|---|
| `uv run python scripts/scaling_bench.py` | rows a second at each thread count |
| `uv run python scripts/memory_bench.py` | peak memory for queries, loops, and the command line |
| `uv run python scripts/windows_bench.py` | window-operator throughput and peak memory |
| `cargo run --release -p rheon-core --example marg_bench` | `marginal` throughput |
| `uv run python scripts/sklearn_comparison.py` | rheon against scikit-learn's `SGDRegressor` |
| `cargo run --release -p rheon-core --example sgd_bench`, and the same with `sgd_signature` | `sgd` per-feature timing |

**Set `RHEON_TIMING=1` to print per-chunk and per-run timing breakdowns to standard error:**

| printed by | once per | fields |
|---|---|---|
| the bank | chunk | wall milliseconds for `extract` (reading columns), `group` (finding each group's rows), `process` (running the models), `assemble` (building outputs), and `total` (sum of those four consecutive parts, `crates/rheon-polars/src/bank.rs`) |
| the command line | run | `read_wait` and `write_wait` (bank thread waits on reader and writer), `bank` (time inside the bank), `writer_busy` (writer time), and `total` (full run, `crates/rheon-polars/src/runner.rs`) |

**Timing output is formatted for humans, so minor releases may change its wording or fields.** Only the exact value `1` enables `RHEON_TIMING` (matching `RHEON_WARN_UNSTABLE`). The bank reads the environment variable once on the process's first chunk, avoiding repeated environment scans whose cost scales with environment size. Set `RHEON_TIMING=1` before starting the process, because changing it after the first chunk affects only new processes.

**Use `RHEON_TIMING=1` for wall-clock totals and a sampling profiler to locate hot functions inside `process`.** Sampling profilers sum CPU time across all threads. For a single-group workload on 14 threads, a 20 ms parallel `assemble` stage appears as 280 ms beside single-threaded `process`. Line-level attribution inside inlined recursion is unreliable. On macOS, build the extension with debug symbols, sample a looping Python process by PID, inspect "Sort by top of stack" in `out.txt`, and disassemble symbols as needed:

```sh
CARGO_PROFILE_RELEASE_STRIP=none CARGO_PROFILE_RELEASE_DEBUG=1 uv run maturin develop --release -m crates/rheon-py/Cargo.toml
sample <pid> 8 -mayDie -file out.txt
nm python/rheon/_rheon.abi3.so
objdump -d python/rheon/_rheon.abi3.so
```

See [CONTRIBUTING.md](../CONTRIBUTING.md) for benchmarking changes against these baselines.

## The current figures

**Each measured throughput and scaling figure reflects one workload on one machine on its measurement date.** For the mechanisms behind these timings and memory footprints, see [Where the time and memory go](explanation/where-the-time-and-memory-go.md).

### Rows a second for each model

Throughput in rows per second for the twenty-two models benchmarked in `scripts/benchmark.py` at typical settings. The remaining forty-four models have no throughput row here. Twenty-six of them, factorization machines, censored regression, multiclass and ordinal classification and dynamic factors among them, have an instruction count that continuous integration holds to a budget (`budgets.toml`). The other eighteen, mostly tree ensembles and their boosting and bagging, have none. The scaling cells in [How cost grows with size](#how-cost-grows-with-size) cover how a model's cost grows.

| | |
|---|---|
| machine | an Apple M4 Pro, one process |
| runs | four runs of `uv run python scripts/benchmark.py --markdown`, each the best of 3 over 200k rows, and the best of the four for each row; measured on 2026-12-30 at commit `7388656ac`, beside a load average of 3.2 to 4.9 |
| noise | the four runs of a row stayed within 5.0% of one another (`deco` at k=20 within 7.0% and `ewridge` with 5 half-lives within 15.3%; most rows within 2.5%), and busy-day runs have varied up to 17% on this host, so treat smaller gaps as noise |
| half-life | 1,000, in every row unless stated otherwise |
| `k`, `K` | `k`: number of features; `K`: number of clusters or hidden states |

[Regression models](models/regression.md) and [Forecasting, kernels, and trees](models/forecasting-and-trees.md):

| model | settings | rows/sec | what sets its speed |
|---|---|---:|---|
| `ewridge` | k=5, 1 target, 1 half-life | 4,631,689 | |
| `ewridge` | k=20, 1 target, 1 half-life | 3,237,248 | |
| `ewridge` | k=50, 1 target, 1 half-life | 1,331,030 | |
| `ewridge` | k=20, 10 targets | 1,573,637 | one shared set of feature sums for all targets |
| `ewridge` | k=20, 5 half-lives, 500 to 2,500 | 1,699,926 | one set of sums per half-life, run in parallel |
| `ewridge` + `conformal` | k=20, 90% interval | 2,969,483 | negligible overhead: reuses the model's existing residual |
| `rls` | k=20, 1 target | 2,408,159 | square-root factorization runs at 74% of `ewridge`'s speed to prevent cancellation on extreme rows |
| `kalman` | k=20, 1 target | 2,329,590 | |
| `kalman` | k=20, `revert_half_life` | 2,252,562 | |
| `lasso` | k=20, 1 target (3-point path) | 1,817,021 | |
| `huber` | k=20, 1 target | 3,106,917 | |
| `quantile` | k=20, the median | 1,229,199 | |
| `sgd` | k=20, squared loss, `standardize=False` | 6,336,107 | raw gradient step; default `standardize=True` scales each feature per row first |
| `sgd` | k=20, `coef_min=0`, `coef_sum=1`, `standardize=False` | 2,188,582 | simplex projection sorts `2k` breakpoints per row, making `sgd` 2.9× slower |
| `pa` | k=20, `standardize=False` | 6,858,799 | raw projection step, matching `sgd` |
| `ftrl` | k=20, 1 target | 4,733,270 | |
| `holt` | level and trend of one column | 9,656,355 | |

**Multiple targets on the same features share one set of feature sums.** Fitting 10 targets in one `targets` list therefore takes only 2.06× as long as fitting one target.

**A half-life grid maintains one set of sums per half-life and runs them in parallel.** Five half-lives from 500 to 2,500 take 1.60× as long as the shortest half-life alone (`500`, which runs at 2,722,399 rows/s). That single-model baseline is slower than the 1,000 half-life in the table because shorter half-lives trigger solves more frequently.

[Covariance, moments, and dependence](models/covariance-and-moments.md):

| model | settings | rows/sec | what sets its speed |
|---|---|---:|---|
| `ew_cov` | k=20: mean, std, corr (230 statistics) | 2,640,584 | |
| `ew_cov` | k=20: mean, mahal, `mahal_q0.99` | 1,087,147 | Mahalanobis distance Cholesky-factors a `k × k` matrix every row |
| `ew_cov` | k=20: mean, cov, lags 1–5 | 1,610,166 | |
| `marginal` | 20 features against one target | 9,146,550 | `O(k)` pairs per row, emitting only `weight_sum` (pairs are read from state afterward) |
| `deco` | k=20, one equicorrelation | 4,392,037 | one scalar across all `m` series in `O(m)` per row, avoiding `m × m` factorization |
| `deco` | k=20 in 4 blocks | 2,375,076 | |
| `rcov` | 4 features, kernel, blocks of 1000 | 11,166,920 | accumulates per row and evaluates the kernel only when a block closes |
| `audit` | 20 columns, 256 counters each | 1,506,213 | refreshes every column's counters and metrics per row, emitting only `weight_sum` |

[Clustering and classification](models/clustering.md):

| model | settings | rows/sec | what sets its speed |
|---|---|---:|---|
| `ew_class` | k=20, 3 classes, full covariance | 322,292 | scores each class's predictive Student-t density, factoring every class's `k × k` covariance every row |
| `ew_class` | k=20, 3 classes, tied covariance | 663,986 | factors one shared `k × k` covariance per row (2.1× faster than `"full"`) |
| `ew_class` | k=20, 3 classes, diagonal | 1,383,231 | per-class variances only, with no matrix factorization (2.1× faster than `"tied"`, 4.3× faster than `"full"`) |
| `kmeans` | 4 features, K=8 | 4,859,849 | computes distance to each center |
| `kmeans` | k=20, K=8 | 3,123,361 | computes distance to each center |
| `micro` | 4 features, `eps=1` | 7,144,091 | computes distance to each center |

[Sequential tests and regimes](models/regimes.md):

| model | settings | rows/sec | what sets its speed |
|---|---|---:|---|
| `seqtest` | sign of one column | 12,776,457 | handful of scalar operations per row |
| `corrchange` | 4 features, monitor, `window_rows=500` | 6,438,062 | |
| `corrchange` | 4 features, window 100, permute every 500 | 2,355,692 | permutation null redraws |
| `bocpd` | 4 features, `covariance_type="diag"`, `degrees_of_freedom_prior` 3 (default), `max_run=200` | 733,647 (2027-01-01, load average 10) | number of active run lengths; 1,986,281 beside it at `max_break_date_error=inf` |
| `bocpd` | 4 features, `covariance_type="full"`, `degrees_of_freedom_prior=6.0` (default, `d + 2`), `max_run=200` | 339,403 (2027-01-01, load average 10) | number of active run lengths; 1,081,590 beside it at `max_break_date_error=inf` |
| `hmm` | 4 features, K=2 | 2,319,822 | factors one `k × k` covariance per hidden state per row (like `ew_class`, with latent states) |
| `hmm` | k=20, K=2 | 525,209 | |

**`corrchange(kind="window")` runs at a little over one-third the speed of `kind="monitor"` because its permutation null redraws `n_perm` statistics every `permute_every_rows` rows.** Supplying a numeric `crit` fixes the threshold and skips all permutation redraws.

**`bocpd` scales directly with the number of live run lengths, so a larger `max_break_date_error` or `prune_below` speeds it up.** Per-row work is `O(runs · d)` for `d` features under `covariance_type="diag"`, and `O(runs · d³)` under `"full"` (which factors each run's `d × d` scale matrix every row). `prune_below` drops run lengths holding less than that probability share, except those `max_break_date_error` keeps so that a break is not missed, about 20 to 30 of them at the default `0.5`. `max_run` (default 10,000) sets a hard cap. Without any of them, active runs grow by one per row, making a stream `O(rows²)`.

Changepoints collapse the posterior to a few dozen run lengths, so `bocpd` runs faster on streams that break. Stationary streams of one feature spread mass over hundreds or thousands of run lengths.

**Single-feature `bocpd` is the slowest regime: one feature takes roughly 10× longer per row than two features.** A single column carries weak evidence about run length, leaving posterior mass spread across many active runs above `prune_below`. By contrast, four features concentrate mass onto a few runs, and almost all of the cost is the runs `max_break_date_error` keeps. On i.i.d. standard-normal rows, in µs a row (60,000 rows, 20,000 for one feature at `1e-6`; one Apple M4 Pro thread, default `max_run` 10,000, measured on 2027-01-01 at load average 10 to 11, best of two or three):

| features | `prune_below` | `max_break_date_error=0.5`, the default | `max_break_date_error=inf` |
|---:|---|---:|---:|
| 1 | `1e-6`, the default | 25 | 12 |
| 2 | `1e-6`, the default | 2.3 | 0.89 |
| 4 | `1e-6`, the default | 2.2 | 0.50 |
| 1 | `1e-4` | 2.1 | 0.61 |
| 1 | `1e-3` | 1.9 | 0.42 |

For higher throughput on a single-feature stream, increase `prune_below` or lower `max_run`. Both trim active run lengths and can shift `p_change` and `run_mode`. With two features or more, `prune_below` changes little. `max_break_date_error=inf` is the faster setting there, and from five features up it [misses many breaks](models/regimes.md#bocpd--how-long-has-this-regime-lasted).

### The bank's work around a row

**Below roughly 50 features, bank overhead matches or exceeds the model's own step.** Around each row, the bank advances clocks, tracks schedules, extracts input columns, and writes output fields. A standalone Rust harness (not kept in the repository) timed each model's raw step against a single-frame bank `fit_predict` call on the same rows. It ran one spec over one group on one thread after warm-up, using the system allocator and taking the best of eight passes. Measured on 2026-11-03 at load average 5.0 using the same build setup as [Rows a second for each model](#rows-a-second-for-each-model), in ns per row:

| model | features | the model's step | through the bank | bank over step |
|---|---:|---:|---:|---:|
| `seqtest` | 0 | 13 | 73 | 5.6× |
| `sgd` | 5 | 46 | 139 | 3.0× |
| `ewridge` | 5 | 107 | 217 | 2.0× |
| `ew_cov`, 23 fields | 5 | 46 | 148 | 3.2× |
| `sgd` | 50 | 158 | 300 | 1.9× |
| `ewridge` | 50 | 795 | 955 | 1.2× |
| `ew_cov`, 1,328 fields | 50 | 1,431 | 4,228 | 3.0× |
| `sgd` | 500 | 1,345 | 2,360 | 1.8× |
| `ewridge` | 500 | 94,226 | 111,804 | 1.2× |
| `ew_cov`, 125,753 fields | 500 | 120,315 | 604,538 | 5.0× |

### A query against the eager bank

**With many groups, a Polars query runs slightly slower per row than an eager bank because Polars hands over smaller chunks.** This comparison times `pl.scan_parquet(...).rheon.fit_predict([spec]).collect()` against `ModelBank([spec]).fit_predict(df)` on 1M rows of 5-feature `ewridge` across all threads. Figures are the best of five runs across two rounds on the 1.3.0 build (measured on 2026-10-24 at load average 1.9 to 3.4, in ns per row):

| groups | the query | the eager bank |
|---|---:|---:|
| 10,000 | 236 | 140 |
| 1,000 | 85 | 66 |
| one group | 205 | 196 |

**At 20 features, a streaming query reads Parquet and fits at over 11 million rows per second.** The workload fits 4M rows of 20-feature `ewridge` over 64 groups with a clock, half-life 1,000, and `min_weight` 25 (matching [Rows a second at each thread count](#rows-a-second-at-each-thread-count)). Running `pl.scan_parquet(...).rheon.fit_predict([spec]).collect()` reached 11.5M rows/s on 14 cores and 11.3M on 8 cores. The eager bank (including its file read) ran at 9.6M and 8.4M rows/s. Figures are best of three on 2.0.0's main build (`c34869bc`), measured on 2026-11-20 at load average ~6.

### Serving against learning

**`predict` skips state updates, running faster than `fit_predict` — especially on wide models.** On a single 1M-row frame of one group with `ewridge`, `ModelBank([spec]).predict(df)` ran 1.85× faster than `ModelBank([spec]).fit_predict(df)` at k=5 and 2.82× faster at k=20. Measured on 2026-09-29 on a build one day before 0.13.0 (repetitions and load average not recorded).

### Rows a second at each thread count

**A bank parallelizes across specs and groups, scaling with thread count as long as enough independent work exists.** Throughput for 20-feature `ewridge` across 64 groups by thread count (measured on 2026-09-29 on 0.13.0 at load average 1.9 to 2.1). `scripts/scaling_bench.py --markdown` ran each thread count in its own process, taking the best of three runs:

| threads | 1 | 2 | 4 | 8 | 14 |
|---|---:|---:|---:|---:|---:|
| rows/s | 0.98M | 1.89M | 3.44M | 5.98M | 7.08M |

See [Use more cores](how-to/use-more-cores.md) for setting thread counts, exposing parallelism, and running factor-set grids in one pass.

### Peak memory of each way of running a bank

**Model-bank memory stays constant as stream length grows, while any rise in peak memory comes from freed pages retained by the allocator.** Measured on 2026-10-24 as peak memory footprint on macOS (Polars 2.0.0, 14 cores). The workload reads and writes Parquet for a 20-feature `ewridge` over 32 groups with clock, weight, and group columns. Repeating the 3M-row dataset four times produces 12M rows with identical model state. `scripts/memory_bench.py` builds the file and runs both cases:

| what you write | 3M rows | 12M rows | what it is |
|---|---:|---:|---|
| `lf.rheon.fit_predict([spec])` | 1.2 GB | 1.8 GB | the bank inside a query |
| `for chunk in lf.collect_batches(): bank.fit_predict(chunk)` | 1.1 GB | 1.5 GB | your own loop |

Bank state does not grow between 3M and 12M rows. Setting `_RJEM_MALLOC_CONF=dirty_decay_ms:0,muzzy_decay_ms:0` returns freed pages immediately, holding the query to 0.86 GB at 3M rows and 0.95 GB at 12M rows. Nearly all remaining memory is Polars reading ahead in the Parquet file. For an even tighter footprint, see [Peak memory of the command line](#peak-memory-of-the-command-line).

### Peak memory of the command line

**Command-line peak memory stays bounded across stream lengths — 0.75 GB at 3M rows and 0.86 GB at 24M rows — because its allocator reuses freed pages across all threads.** This runs the workload from [Peak memory of each way of running a bank](#peak-memory-of-each-way-of-running-a-bank) (measured on 2026-10-24, macOS, Polars 2.0.0, 14 cores, `ewridge` with 20 features, Parquet in and out). Repeating the 3M-row file eight times yields 24M rows with identical state. Measured by `scripts/memory_bench.py`:

| what you run | 3M rows | 12M rows | 24M rows |
|---|---:|---:|---:|
| `rheon --config` | 0.75 GB | 0.85 GB | 0.86 GB |
| `rheon --config`, with `POLARS_ROW_GROUP_PREFETCH_SIZE=1` | 0.42 GB | 0.43 GB | 0.44 GB |

Bank memory stays constant with row count while the allocator reuses freed pages. Setting `POLARS_ROW_GROUP_PREFETCH_SIZE=1` cuts Polars read-ahead buffering roughly in half.

**Allocator configuration sets this bound.** Off Windows, the `rheon` binary configures jemalloc with one shared arena across all threads (`narenas:1`). By default, jemalloc allocates four arenas per core and retains freed pages inside each arena for ten seconds, returning them only to threads pinned to that arena. Reader, bank, and writer buffers then strand pages across arenas, inflating peak footprint to 0.94 GB (3M rows), 1.36 GB (12M), and 1.48 GB (24M). Using one arena adds no measurable contention: the 12M-row run uses 24.5 s of CPU time either way.

**`_RJEM_MALLOC_CONF` overrides the binary's jemalloc defaults.** Setting `_RJEM_MALLOC_CONF=dirty_decay_ms:0` returns freed pages immediately (0.74, 0.76, and 0.78 GB) at roughly 18% higher CPU time. Pairing `POLARS_ROW_GROUP_PREFETCH_SIZE=1` with the system allocator trims peak footprint further to 0.21-0.23 GB, at a speed penalty. On 1M rows of 5-feature `ewridge` (best of five runs), the system allocator ran 1.6× slower with 1,000 one-row groups per chunk and 1.2× slower with one group. On Windows, the binary uses mimalloc (not benchmarked here).

### Polars' rolling windows against a spec's groups

**Grouped Polars `rolling` windows materialize all input rows, whereas a spec with `group=` retains only compact running sums per group.** Peak memory footprint of a Polars rolling window using `.over("group")` or `group_by=` on 12M rows (measured on 2026-09-02):

| a rolling window | peak memory |
|---|---:|
| with `.over("group")` | 6.5 GB |
| with `group_by=` | 1.7 GB |
| without groups | 0.25–0.28 GB |

### What a window operator costs

**Window operators such as `rp.ops.ewm_mean` do constant work per row regardless of window length and retain roughly one window of rows.** Adding a window through `with_windows` stays within 0.04 GB of a plain Parquet read-and-write pass. Measured on 16M rows arriving at ~2 rows/s on the clock (Parquet in and out, one group, measured on 2026-10-03 at load average 5.0 to 6.0). `scripts/windows_bench.py` runs each case in a separate process and reads peak RSS via `getrusage` (which includes mapped file pages):

| what runs | time | peak memory |
|---|---:|---:|
| reading and writing the file, and nothing else | 0.40 s | 1.03 GB |
| a forward VWAP through `with_windows` | 2.43 s | 0.99 GB |
| the same VWAP through Polars' `rolling` recipe | 19.52 s | 5.24 GB |
| a model with a formula target, which the bank resolves itself: the native form | 9.37 s | 1.09 GB |
| the window written by `with_windows(..., like=spec)` and fed back as a plain target: the column form | 5.87 s | 1.23 GB |

**Sparse inputs with mostly null rows cost about the same as dense inputs.** Every row (null or valued) enters the operator's queue. Each read resumes searching for the oldest non-null row where the prior search stopped, scanning each null row at most once. On 300k rows with a 2,000-row window and one non-null value per 5,000 rows, throughput measured 184 ns/row backward and 195 ns/row forward (best of two runs, load average 3.3, measured on 2026-10-24).

**Operators sharing direction (backward or forward), `half_life`, `window_size`, and `closed` share one row queue.** On the same 16M-row benchmark (measured on 2026-10-03 by `scripts/windows_bench.py`), sharing one queue cut runtime to 57% for sixteen operators and 71% for four operators compared with separate queues.

**Precomputing a forward-looking target as a column runs faster, while passing a formula target directly in `targets` uses less memory.** In the column form, `with_windows(..., like=spec)` computes the target column before the bank under the same `embargo`, letting Polars overlap both stages in one query. In the native form, the bank resolves the forward window inline alongside the model, keeping one window state per group. Polars evaluates operator inputs and surrounding arithmetic once per chunk across all groups, so query count stays independent of group count, while per-group window steps execute in plain Rust. A single-group chunk runs one query of each kind. See [Check the targets the model learned](how-to/make-a-target-that-looks-ahead.md#check-the-targets-the-model-learned) for both forms side by side.

## Turning off expensive calculations when you do not need them

**Many models default to accuracy-first settings—per-row Cholesky solves, predictive Student-t densities, opening-row refits, or drift detectors—that you can relax or turn off once you know your workload does not need them.** Every setting here is a standard spec parameter with documented numerical trade-offs.

### Model-specific compute knobs

Use these spec parameters to skip the heaviest per-row or startup operations inside individual models:

| model | expensive default or option | leaner setting | what you save and what you trade |
|---|---|---|---|
| `glm`, `expectile` | solves an $`O(k^3)`$ Cholesky system on every row by default | set `solve_every` / `max_rows_between_solves` (such as every 10 rows); `glm` refuses schedules under `"inverse"`, `"power"`, `"identity"`, and `"sqrt"` links | amortizes $`O(k^3)`$ factorizations across rows; coefficients lag by up to one schedule step |
| `ewridge`, `lasso`, `huber`, `quantile`, `vector_ar` | scheduled solves can still run often under short half-lives | widen `solve_every` and `max_rows_between_solves`; on wide `ewridge`, also set `gram_block_rows` and `gram_threads` | skips redundant Cholesky or coordinate-descent solves between rows |
| `ew_class` | `"full"` predictive Student-t factors all $`C`$ class covariances every row ($`O(C p^3)`$) | switch to `covariance_type="tied"` (2.1× faster at $`p=20`$) or `"diag"` (4.3× faster); use discrete `likelihood=` for counts, indicators, or categories; or pass `reg_param=0.0` (on `"full"`) / `var_smoothing=0.0` (on `"diag"`) | `"tied"` shares one factor; `"diag"` and discrete likelihoods avoid matrix factorization; `reg_param=0.0` switches to cached plug-in Gaussian (re-factoring only the learned class), trading away finite-sample early-row Student-t calibration |
| `kalman` | nonlinear `filter="ukf"` with `"merwe"` sigma points; `smooth_lag` / `emit_smoothed_se=True`; per-target `P` | keep `emit_smoothed_se=False` (default) and omit `smooth_lag`; use `ukf_rule="scalar_index"` on scalar-index nonlinear observations; set `share_p=True` on multi-target linear-Gaussian fits | `"scalar_index"` cuts UKF evaluations from $`2k + 1`$ to 3 quadrature points; `share_p=True` shares one $`k \times k`$ covariance across targets |
| `knn_regressor`, `knn_classifier` | automatic per-window feature scaling (`scale=None`); `aggregation="rbf"` solves a local kernel system per row | pass explicit `scale=[...]` when feature units are fixed; keep `aggregation="mean"` instead of `"rbf"` | skips per-row window spread passes and local RBF solves |
| `dist_fit` | lattice interval likelihood (`resolution=` set) integrates each bin numerically | omit `resolution` for continuous families (`"normal"`, `"lognormal"`, `"gamma"`) when data are not rounded to a coarse grid | avoids per-row CDF interval quadrature and speeds up startup optimization |
| `rcov` | `spot_bandwidth` with `spot_kind="lag1"` and `psd=True` checks and repairs a $`k \times k`$ matrix per row ($`O(k^3)`$) | omit `spot_bandwidth` when block covariances suffice; set `spot_kind="plain"` on clean prices or `psd=False` when raw lag-1 matrices are acceptable | drops per-row $`O(k^3)`$ eigendecomposition repairs down to $`O(k^2)`$ updates |
| `dependence` | computing all five measures (`"mi"`, `"mi_mm"`, `"spearman"`, `"kendall"`, `"xi"`) on every row | request only needed `measures` (for example `["mi"]` avoids window rank sorts); widen `rank_every_rows` or `rank_every` | drops $`O(W(k + T))`$ window scans when mutual information suffices, or amortizes rank recomputations |
| `arf_*`, `online_bagging_*`, `online_boosting_classifier`, `hat_*`, `sgt_*`, `hoeffding_tree_*`, `amrules` | probability `calibration=True` on bagging/boosting classifiers; frequent split tests (`grace_period`); large `n_models`; linear leaf models (`"adaptive"`, `"model"`); ADWIN drift detectors | set `calibration=False` on `online_bagging_classifier` / `online_boosting_classifier`; increase `grace_period` or lower `n_models` and `max_depth`; use `leaf_prediction="majority"` / `"mean"` or `pred_type="mean"`; keep `method="oza"` on bagging/boosting wrappers, pass `adwin_delta=0.0` on `arf_*`, `amrules`, or `method="bole"` boosting, and use `hoeffding_tree_*` instead of `hat_*` on stationary streams | cuts per-row tree traversals, calibration grid work, leaf regressions, and drift-detector overhead |
| `huber`, `quantile`, `glm`, `expectile`, `sgd(loss="huber")` | opening-row batch refit buffer and MAD scale sketch | pass `huber_refit_rows=0`, `quantile_refit_rows=0`, or `refit_rows=0` on clean streams; pass `huber_scale="rms"` when outliers are absent | avoids opening-row buffering and one-time batch IRLS or Newton passes; loses protection against early outlier capture |
| `multinomial`, `ordinal`, `ewridge`, `rls`, `kalman`, `tobit` | per-row `max_se` or `max_error_inflation` variance checks | pass `max_se=float("inf")` or `max_error_inflation=float("inf")` when warm-up gating is handled externally | skips per-row uncertainty quadratic forms and lets early rows emit immediately. On `glm`, `max_se=float("inf")` lifts the limit but does not skip the work: each row's standard error is still computed, because a fit whose matrix cannot be factorized is withheld at any limit |
| `corrchange` | `kind="window"` redraws `n_perm` permutations every `permute_every_rows` | pass a fixed numeric `crit`, widen `permute_every_rows`, or switch to `kind="monitor"` | removes $`O(\text{n\_perm} \cdot W k^2)`$ permutation redraws (more than 2.7× faster in benchmarks) |
| `bocpd` | `covariance_type="full"` ($`O(\text{runs} \cdot d^3)`$) and small `prune_below=1e-6` | switch to `covariance_type="diag"` ($`O(\text{runs} \cdot d)`$), increase `prune_below` (such as `1e-4`), and cap `max_run` | trims active run-length hypotheses dramatically, especially on single-feature streams |
| `garch`, `dcc` | `vol="figarch"` ($`O(M)`$ truncation lags per row); learned `margins` on `dcc` | use `vol="garch"` ($`O(1)`$ per row) when long memory is unnecessary; pass pre-standardized returns with `margins="none"` on `dcc` | avoids $`O(M)`$ lag passes and joint GARCH margin fitting |
| `ew_cov` | requesting `mahal`, `loglik`, `partial_corr`, or frequent `pca` | limit `stats` to the moments you read (`["mean", "var", "corr"]`) and widen `pca_every` | omits per-row $`k \times k`$ Cholesky factorizations and matrix inversions |
| `fm` | field-aware interactions (`fields=[...]`) and high `n_factors` | omit `fields` for a plain factorization machine and keep `n_factors` modest | reduces latent state and per-row work from $`O(k F n_f)`$ to $`O(k n_f)`$ |

### Bank-level diagnostic and serving knobs

Bank-wide output switches and execution methods also control overhead across every spec:

| setting or method | default | leaner choice | effect |
|---|---|---|---|
| `emit_*` diagnostics (`emit_breaks`, `emit_robust_se`, `emit_specification`, `emit_influence`, `emit_error_inflation`, `emit_feature_health`) | all off (`False`) | turn on only the diagnostics you monitor | avoids secondary Gram pairs (`break_wald`), sandwich scores (`emit_robust_se`), and per-row triangular solves |
| `coef_every` | `None` (no per-row coefficient list) | leave `None` or set a wide cadence instead of `coef_every=0`; read final coefficients from `bank.coef()` | avoids allocating and writing a length-$`k`$ coefficient list on every output row |
| `ModelBank.fit` vs. `fit_predict` vs. `predict` | `fit_predict` learns and builds full output structs | call `bank.fit(...)` when you only need final state or `bank.coef()`, and `bank.predict(...)` / `.rheon.predict(...)` for frozen serving | `fit` discards each chunk's output instead of holding output frames in memory; `predict` skips state updates and solves (1.85×–2.82× faster on `ewridge`) |
| `chunk_size` and `--output-layout flat` | `100,000` rows; nested structs | keep `chunk_size` at `100,000` or higher on wide schemas, and use `--output-layout flat` on the command line for wide Parquet outputs | amortizes per-chunk dispatch and speeds Parquet encoding |

## How cost grows with size

**Every surface declares how per-row work and state size grow with each dimension, and automated tests check each declaration across two sizes.** Fixed-size budgets detect regressions against past runs, but miss wrong asymptotic complexity that existed from day one. For example, an accidental `O(groups)` scan per row is invisible on a few groups and gets absorbed into a fixed budget. Checking the *ratio* across two sizes needs no historical baseline: the bound comes straight from the algorithm.

### How a cell is measured

A *cell* pairs one surface with one scaling dimension, such as `ewridge` features, bank spec count, or groups seen by a window. Each cell runs the same workload at sizes `n` and `step·n` (default `step = 8`) over equal row counts after warming up to steady-state memory. Each measurement must satisfy `cost(step·n) / cost(n) <= g(step·n) / g(n)`, where `g` is the declared growth (`1` for constant cost, `log n`, or a power of `n`). Any constant overhead lowers the observed ratio, so only super-declared growth fails.

Five checks cover each cell across both sizes — four native checks in every `cargo test` run, plus Callgrind instruction counts in CI:

| measurement | where | what it reads | allowed past the declared growth, and why |
|---|---|---|---|
| a row's time | `crates/rheon-bench/tests/scaling.rs`, every run of `cargo test` (the essentials) | process CPU time over a block of rows (least of three, the sizes alternating with a large block first and last; wall clock on Windows where CPU time is unavailable). CPU time avoids scheduler inflation: under load 50 on 14 cores, wall-clock ratios for O(1) cells reach 25-33x. A step in the machine's speed inside one reading (a thread moved to an efficiency core reads a block 1.75-6.2x slower) can read only the large size slow where a small block runs first, so a large block brackets the reading. A reading past its bound is read again, afresh, and the cell fails only when both readings are past it: a real growth is in every reading, a machine's step at one moment is not, so a chance `a` that a cell's reading fails for the machine becomes about `a^2` | `step^0.5` (2.8× at step 8): cache and load noise shift wall/CPU timing, whereas a wrong exponent jumps by a full step (8×) |
| a row's allocations | the same | allocator call count across all threads except the test harness (libtest's main thread and other test threads outside timed blocks) | 25% (vector doubling or hash-table resizing at one size only), or up to 4 allocations per block regardless of ratio (a true per-row leak adds at least 200 per block) |
| the saved state | the same | serialized msgpack state bytes | 25%, same margin as allocations |
| the state's heap | the same | bytes freed when dropping the workload after dropping its input rows (for the command line, peak live heap above baseline) | 25%, same margin as allocations |
| a row's instructions | `.github/workflows/budgets.yml`, Callgrind, on every push (the `scale_*` cases) | exact executed instruction count per block in one run | 10% (`[scaling]` in `budgets.toml`): exact counts absorb only slight structural depth growth at the larger size |

Instruction counts catch subtle growth that timing misses, while timing catches cache effects cheaply across all 169 cells. Because cache misses slow a larger size without adding instructions, timed checks allow a 2.8× margin that Callgrind does not need. Callgrind runs on Linux only across the 25 cells listed in `BENCH_CELLS` (`crates/rheon-bench/src/scaling.rs`): three models' history cells, widths of `ewridge`, `sgd`, `ew_cov`, and `marginal`, `ew_cov.window`, spec counts, O(1) bank/window/`refresh_time` cells, `windows.kernels`, and `bank.label_clock`. `scripts/budgets.py check` enforces `[scaling.cells]` on every run, including measuring runs, because wrong scaling is a bug rather than a baseline to re-measure.

Each workload receives owned row copies mirroring real stream chunks. Slicing one parent frame shares its underlying buffer. Any state retaining a row reference (such as the window core's last row) would keep the entire parent alive and make heap memory look linear in stream length.

`tests/test_scaling.py` (extended tier) applies the same ratio check to Python wrappers. It times chunked `ModelBank.fit_predict` and the lazy query reader behind `LazyFrame.rheon.fit_predict` across spec counts (at large and small chunk sizes) and across stream length.

Any cell exceeding its declaration is a *finding* that fails the extended tier until fixed. Declarations change only when the algorithm's true complexity is higher by design, with the reason recorded in the table.

### The table

**169 cells span 37 model kinds (128 cells), the bank (20), the command line (3), window operators (9), `refresh_time` (6), `merge` `carry` (2), and the internal gradient-boosted tree sampler (2).** Each row lists the varied dimension `n`, small and large sizes, declared per-row work and state growth, and algorithmic rationale. The final column reports the four native ratios (large over small): per-row time, per-row allocations, saved state bytes, and heap bytes. `(CI)` marks the 25 cells counted under Callgrind. Ratios below 1 reflect fixed overhead amortized across more rows or a buffer peaking at the smaller size.

Run `SCALING_REPORT=1 cargo test -p rheon-bench --test scaling -- --nocapture` to print fresh native ratios. Baseline ratios were measured on `2026-11-05` with a debug build. Subsequent additions and re-measurements ran on these dates:

| cells | date | build | load average |
|---|---|---|---|
| baseline set | `2026-11-05` | debug | — |
| two `.window` cells (after flat snapshot layout) | `2026-11-06` | debug | — |
| `bank.label_clock` | `2026-11-08` | debug | 5 |
| `windows.rows_held` | `2026-11-20` | `--release` | 7 |
| four `hawkes` cells | `2026-11-21` | debug | 5 |
| four `expectile` cells | `2026-11-21` | debug | 14 |
| three `garch` cells | `2026-11-21` | debug | 11 |
| two `dcc` cells | `2026-11-22` | debug | 9 |
| four `realized` cells | `2026-11-22` | debug | 0.5 |
| two `refresh.age_` and two `merge.carry_` cells | `2026-11-22` | debug | 3 |
| three `tdigest` cells | `2026-11-22` | debug | 3 |
| four `power_variation` cells | `2026-11-23` | debug | 1 |
| three `ddsketch` cells | `2026-11-23` | debug | 2 |
| three `isotonic` cells | `2026-11-24` | debug | 12 |
| four `krls` cells | `2026-11-27` | debug | 7 |
| `bank.chunk_rows_long` | `2026-12-15` | `--release` | 8 |
| twelve online bagging and boosting cells | `2026-12-19` | `--release` | 9 |
| two `rcov.spot_` cells | `2026-12-22` | debug | 20 |

| cell | the size | n → step·n | a row's work | state | why | time · allocations · saved · heap, ratio |
|---|---|---|---|---|---|---|
| `ewridge.k` (CI) | features k, no solve due | 4 → 32 | O(n^2) | O(n^2) | a row is the Gram's rank-one update, k² entries; the state is the Gram | 4.97 · 1.00 · 13.43 · 4.70 |
| `ewridge.solve_k` | features k, a solve every row | 4 → 32 | O(n^3) | O(n^2) | a solve factorizes the k×k Gram, k³/3 | 36.01 · 1.00 · 13.41 · 5.65 |
| `ewridge.targets` | targets T | 1 → 8 | O(n) | O(n) | each target keeps its cross-moments with the features (k a target) and its own solve | 1.67 · 1.37 · 3.01 · 1.55 |
| `ewridge.ridge_grid` | ridge values G, a solve every row | 1 → 8 | O(n) | O(n) | one solve and one coefficient vector per value, from one set of sums | 7.97 · 6.72 · 1.72 · 2.24 |
| `ewridge.feature_sets` | feature sets S, a solve every row | 1 → 8 | O(n) | O(n) | one solve and one coefficient vector per set, from one set of sums | 7.70 · 6.77 · 1.73 · 2.32 |
| `ewridge.window` | window W clock units | 500 → 4,000 | O(1) | O(n) | a row adds a snapshot and subtracts the one leaving; the window keeps a snapshot a row | 0.71 · 0.83 · 8.23 · 7.95 |
| `ewridge.gram_block` | Gram block B rows | 8 → 64 | O(1) | O(n) | the block's rows are merged once a block, the same work a row; the block holds B rows | 0.51 · 0.18 · 2.53 · 1.60 |
| `ewridge.history` (CI) | rows already seen | 1,000 → 8,000 | O(1) | O(1) | running sums: nothing grows with the stream | 0.99 · 0.85 · 1.00 · 1.00 |
| `rls.k` | features k | 4 → 32 | O(n^2) | O(n^2) | the inverse's rank-one update, k² | 9.33 · 1.00 · 26.27 · 6.39 |
| `rls.targets` | targets T | 1 → 8 | O(n) | O(n) | one inverse shared, a coefficient vector a target | 3.68 · 1.00 · 2.24 · 1.66 |
| `rls.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the inverse and the coefficients only | 1.00 · 1.00 · 1.00 · 1.00 |
| `lasso.k` | features k, no solve due | 4 → 32 | O(n^2) | O(n^2) | the Gram's update, k² | 4.41 · 1.00 · 12.72 · 4.06 |
| `lasso.path` | penalties P | 2 → 16 | O(n) | O(n) | each penalty's fit is read and predicts every row, k a penalty | 3.32 · 2.16 · 1.78 · 1.38 |
| `lasso.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | running sums | 0.97 · 0.85 · 1.00 · 1.00 |
| `kalman.k` | features k | 4 → 32 | O(n^2) | O(n^2) | the covariance P's update, k² | 10.04 · 1.00 · 17.62 · 5.12 |
| `kalman.targets` | targets T | 1 → 8 | O(n) | O(n) | a filter a target | 5.72 · 1.00 · 5.15 · 2.63 |
| `kalman.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the filter's state only | 1.00 · 1.00 · 1.00 · 1.00 |
| `huber.k` | features k, no solve due | 4 → 32 | O(n^2) | O(n^2) | the weighted Gram's update, k² | 4.95 · 1.12 · 2.52 · 4.53 |
| `huber.targets` | targets T | 1 → 8 | O(n) | O(n) | a weighted Gram and scale a target | 7.57 · 1.33 · 6.53 · 3.21 |
| `huber.feature_sets` | feature sets S, a solve every row | 1 → 8 | O(n) | O(n) | a solve a set | 7.74 · 1.00 · 1.13 · 1.31 |
| `huber.refit_rows` | rows held for the first refit, R | 1,000 → 8,000 | O(log n) | O(n) | a held residual enters an ordered tree, log R; the buffer holds R rows | 0.83 · 1.00 · 8.69 · 7.66 |
| `huber.history` (CI) | rows already seen | 1,000 → 8,000 | O(1) | O(1) | after its refit the model keeps its sums and the scale's sketch | 0.97 · 0.88 · 1.00 · 1.00 |
| `quantile.k` | features k, no solve due | 4 → 32 | O(n^2) | O(n^2) | the weighted Gram's update, k² | 24.22 · 1.07 · 2.66 · 4.34 |
| `quantile.refit_rows` | rows held for the first refit, R | 1,000 → 8,000 | O(log n) | O(n) | as huber's | 0.91 · 0.78 · 8.67 · 7.65 |
| `quantile.history` (CI) | rows already seen | 1,000 → 8,000 | O(1) | O(1) | as huber's | 1.00 · 0.91 · 1.06 · 1.02 |
| `sgd.k` (CI) | features k | 4 → 32 | O(n) | O(n) | one gradient step, k | 2.68 · 1.00 · 3.36 · 1.89 |
| `sgd.targets` | targets T | 1 → 8 | O(n) | O(n) | a step a target | 4.09 · 1.00 · 3.23 · 1.67 |
| `sgd.refit_rows` | rows held for the first refit, R | 1,000 → 8,000 | O(log n) | O(n) | as huber's | 1.17 · 1.00 · 8.72 · 7.82 |
| `sgd.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | coefficients and scales only | 1.00 · 1.00 · 1.00 · 1.00 |
| `pa.k` | features k | 4 → 32 | O(n) | O(n) | one projection, k | 3.33 · 1.00 · 4.01 · 1.94 |
| `pa.targets` | targets T | 1 → 8 | O(n) | O(n) | a projection a target | 3.22 · 1.00 · 2.92 · 1.64 |
| `pa.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | coefficients only | 1.00 · 1.00 · 1.00 · 1.00 |
| `glm.k` | features k | 4 → 32 | O(n³) | O(n²) | a Cholesky of `G + R I` a row and target, `G` of k² | 57.97 · 1.00 · 18.71 · 8.03 |
| `glm.targets` | targets T | 1 → 8 | O(n) | O(n) | a Gram and a solve a target | 8.02 · 1.00 · 6.92 · 2.31 |
| `glm.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the refit's buffer freed once it ran | 1.01 · 1.00 · 1.00 · 1.00 |
| `tobit.k` | features k | 4 → 32 | O(n³) | O(n²) | a row's terms added to the sums, their Cholesky at k + 2 unknowns and the closed-form root, a row and target | 20.27 · 1.00 · 13.48 · 6.73 |
| `tobit.targets` | targets T | 1 → 8 | O(n) | O(n) | the sums and their root a target | 7.54 · 1.00 · 6.63 · 2.38 |
| `tobit.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the start's buffer freed once its refits commit | 1.02 · 1.00 · 1.00 · 1.00 |
| `expectile.k` | features k | 4 → 32 | O(n³) | O(n²) | a rank-one update of the mean-form Gram and its Cholesky a row and target, `G` of k² | 55.62 · 1.00 · 15.39 · 10.88 |
| `expectile.targets` | targets T | 1 → 8 | O(n) | O(n) | a Gram and a solve a target | 7.75 · 1.00 · 6.84 · 1.17 |
| `expectile.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the refit's buffer freed once it ran | 1.00 · 1.00 · 1.00 · 1.00 |
| `expectile.window` | `window_rows` N | 50 → 400 | O(n) | O(n) | each row refits the window's N rows exactly, a weighted least-squares solve over them a pass, warm-started so a pass or two | 7.54 · 0.97 · 7.55 · 5.97 |
| `ftrl.k` | features k | 4 → 32 | O(n) | O(n) | per-coordinate running sums, k | 4.74 · 1.00 · 3.99 · 1.69 |
| `ftrl.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | running sums only | 0.99 · 1.00 · 1.00 · 1.00 |
| `holt.targets` | targets T | 1 → 8 | O(n) | O(n) | a level and trend a target | 4.95 · 1.00 · 4.99 · 1.35 |
| `holt.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | level and trend only | 0.99 · 1.00 · 1.00 · 1.00 |
| `ew_cov.k` (CI) | columns k | 4 → 32 | O(n^2) | O(n^2) | the co-moments' rank-one update, k² | 14.98 · 1.00 · 27.25 · 6.03 |
| `ew_cov.lags` | lags L | 1 → 8 | O(n) | O(n) | a lagged co-moment block a lag | 2.51 · 1.00 · 3.33 · 1.49 |
| `ew_cov.window` (CI) | window W clock units | 500 → 4,000 | O(1) | O(n) | a snapshot added and one subtracted a row; a snapshot a row held | 1.00 · 1.00 · 8.23 · 7.86 |
| `ew_cov.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | moments only | 1.00 · 1.00 · 1.00 · 1.00 |
| `pca.k` | columns k | 4 → 32 | O(n) | O(n) | a few rotation sweeps over the 3 kept directions and the row, each of k; the directions held | 3.48 · 1.00 · 5.89 · 2.72 |
| `pca.components` | components r, of 16 columns | 1 → 8 | O(n^2) | O(n) | the sweeps rotate each pair of the r + 1 kept directions and the row; r + 1 directions held | 13.21 · 1.00 · 2.32 · 2.42 |
| `pca.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the directions and the moments only | 1.03 · 1.00 · 1.00 · 1.00 |
| `marginal.k` (CI) | features p | 4 → 32 | O(n) | O(n) | each feature's pair with the target, p | 2.63 · 1.00 · 4.59 · 1.40 |
| `marginal.targets` | targets T | 1 → 8 | O(n) | O(n) | p pairs a target | 6.14 · 1.00 · 6.67 · 1.92 |
| `marginal.lags` | lags L | 1 → 8 | O(n) | O(n) | each lag's pair moments, p·L | 3.49 · 1.00 · 3.56 · 1.74 |
| `marginal.bins` | bins B a feature | 4 → 32 | O(log n) | O(n) | one search of B−1 edges a feature, log B; B cells a pair | 1.15 · 1.00 · 6.26 · 2.49 |
| `marginal.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | moments only | 1.00 · 1.00 · 1.00 · 1.00 |
| `deco.k` | columns m | 4 → 32 | O(n) | O(n) | standardized sums, m a row | 1.24 · 1.00 · 4.75 · 1.42 |
| `deco.blocks` | blocks K | 1 → 8 | O(n^2) | O(n^2) | a level a block and a pair of blocks, K² | 11.26 · 1.00 · 10.72 · 2.64 |
| `deco.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | sums only | 1.01 · 1.00 · 1.00 · 1.00 |
| `rcov.k` | columns k | 2 → 16 | O(n^2) | O(n^2) | each lag of the kernel adds a k×k outer product (H·k²); the ring holds H rows of k | 11.38 · 1.00 · 42.15 · 25.63 |
| `rcov.block_rows` | block length n | 500 → 4,000 | O(n^(3/5)) | O(n^(3/5)) | the automatic bandwidth's ring depth is c·n^(3/5) lags, read a row | 3.34 · 1.00 · 3.22 · 3.13 |
| `rcov.spot_k` | columns k | 4 → 32 | O(n^3) | O(n^2) | the covariance at each row: the test for a negative eigenvalue factors the k×k matrix; the state is its upper triangle and the last return | 48.76 · 1.00 · 9.48 · 6.61 |
| `rcov.spot_history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | decayed sums only | 1.00 · 1.00 · 1.00 · 1.00 |
| `hmm.states` | states K | 2 → 16 | O(n^2) | O(n^2) | the forward filter's K×K transition | 8.16 · 1.00 · 10.01 · 1.52 |
| `hmm.k` | columns d, diagonal | 2 → 16 | O(n) | O(n) | a diagonal state keeps d variances | 1.71 · 1.00 · 3.09 · 1.02 |
| `hmm.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | states and counts only | 1.00 · 0.50 · 1.00 · 1.00 |
| `kmeans.clusters` | clusters K | 2 → 16 | O(n) | O(n) | the nearest of K centers | 3.80 · 0.28 · 3.90 · 2.80 |
| `kmeans.k` | columns p | 4 → 32 | O(n) | O(n) | a distance is p | 4.46 · 1.00 · 6.51 · 3.43 |
| `kmeans.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | centers only | 1.00 · 1.00 · 1.00 · 1.00 |
| `micro.max_clusters` | micro-clusters m | 8 → 64 | O(n) | O(n) | the nearest of m summaries | 5.07 · 0.51 · 4.57 · 3.51 |
| `micro.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | at most m summaries | 1.00 · 1.00 · 1.00 · 1.00 |
| `ew_class.classes` | classes C | 2 → 16 | O(n) | O(n) | a learned row updates its class; a prediction forms each class's density | 5.20 · 1.00 · 7.70 · 4.36 |
| `ew_class.k` | features k, full covariance | 4 → 16 | O(n^3) | O(n^2) | every class is factorized, k³; a class keeps k² | 8.43 · 1.00 · 9.00 · 3.60 |
| `ew_class.k_diag` | features k, diagonal | 4 → 32 | O(n) | O(n) | a diagonal class keeps k variances | 3.14 · 1.00 · 5.05 · 1.72 |
| `ew_class.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | class moments only | 1.00 · 1.00 · 1.00 · 1.00 |
| `online_bagging_classifier.k` | features k, 3 members over Hoeffding trees | 4 → 32 | O(n) | O(n) | each member's leaves observe k features | 2.35 · 1.00 · 2.82 · 1.90 |
| `online_bagging_classifier.classes` | classes C, 3 members | 2 → 16 | O(n) | O(n) | a leaf counts each class | 2.72 · 1.00 · 2.48 · 1.71 |
| `online_bagging_classifier.members` | members M | 2 → 16 | O(n) | O(n) | a row reads and steps each member and, under ADWIN, its detector | 4.81 · 2.47 · 5.83 · 5.69 |
| `online_bagging_classifier.history` | rows already seen, under `max_state_bytes` | 10,000 → 80,000 | O(1) | O(1) | the byte cap bounds every member's tree | 1.00 · 1.00 · 1.01 · 1.00 |
| `online_bagging_regressor.k` | features k, 3 members over Hoeffding trees | 4 → 32 | O(n) | O(n) | each member's leaves observe k features and fit a k-coefficient model | 2.85 · 1.00 · 6.53 · 5.03 |
| `online_bagging_regressor.targets` | targets T, 3 members | 1 → 8 | O(n) | O(n) | a leaf keeps each target's statistics | 4.41 · 2.23 · 6.84 · 5.45 |
| `online_bagging_regressor.members` | members M | 2 → 16 | O(n) | O(n) | a row reads and steps each member and, under ADWIN, its detector | 5.57 · 2.86 · 7.68 · 7.34 |
| `online_bagging_regressor.history` | rows already seen, under `max_state_bytes` | 10,000 → 80,000 | O(1) | O(1) | the byte cap bounds every member's tree | 1.00 · 1.00 · 1.03 · 1.00 |
| `online_boosting_classifier.k` | features k, 3 members over Hoeffding trees | 4 → 32 | O(n) | O(n) | each member's leaves observe k features | 2.40 · 1.00 · 2.83 · 1.89 |
| `online_boosting_classifier.classes` | classes C, 3 members | 2 → 16 | O(n) | O(n) | a leaf counts each class; the calibration reads its fixed grid once a class | 3.10 · 1.03 · 2.46 · 1.70 |
| `online_boosting_classifier.members` | members M | 2 → 16 | O(n) | O(n) | a row passes each member in turn, reweighted by the members before it | 4.13 · 2.95 · 5.77 · 5.65 |
| `online_boosting_classifier.history` | rows already seen, under `max_state_bytes` | 10,000 → 80,000 | O(1) | O(1) | the byte cap bounds every member's tree | 1.00 · 1.00 · 1.00 · 1.00 |
| `seqtest.targets` | targets T | 1 → 8 | O(n) | O(n) | a test a target | 4.85 · 1.00 · 4.60 · 1.37 |
| `seqtest.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | running evidence only | 0.98 · 1.00 · 1.00 · 1.00 |
| `corrchange.k` | columns k, monitor | 2 → 16 | O(n^2) | O(n^2) | every pair's correlation, k² | 38.98 · 1.24 · 3.21 · 1.02 |
| `corrchange.window` | window W rows | 100 → 800 | O(1) | O(n) | each window merged from block summaries: the rows at its two ends and a few merges, about k³ a row; 2W rows held, and the summaries of at most 2W/b blocks | 0.94 · 0.98 · 7.78 · 7.27 |
| `corrchange.window_crit` | window W rows, a fixed threshold | 100 → 800 | O(1) | O(n) | same block-summary merge, with no permutation drawn | 0.96 · 0.98 · 7.78 · 7.27 |
| `corrchange.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the two windows only | 1.00 · 1.00 · 1.00 · 1.00 |
| `bocpd.max_run` | runs R | 25 → 200 | O(n) | O(n) | each run's running sums, R·d | 9.14 · 1.00 · 7.45 · 4.55 |
| `bocpd.k` | columns d, diagonal | 2 → 16 | O(n) | O(n) | R·d | 3.19 · 1.00 · 5.89 · 2.19 |
| `bocpd.k_full` | columns d, full | 2 → 8 | O(n^3) | O(n^2) | each run's scale factorized, R·d³; R·d² held | 6.40 · 1.00 · 7.21 · 2.59 |
| `bocpd.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | at most R runs | 0.99 · 1.00 · 1.00 · 1.00 |
| `audit.k` | columns c | 4 → 32 | O(n) | O(n) | each column's counters | 7.57 · 7.68 · 7.89 · 7.27 |
| `audit.pairs` | columns c, pairs | 4 → 32 | O(n^2) | O(n^2) | every pair's moments, c² | 12.44 · 7.68 · 9.35 · 7.66 |
| `audit.distinct_cap` | counter cap D | 32 → 256 | O(1) | O(n) | a value is a hash lookup; a table full empties in O(D) once per D new values; D counters held | 1.01 · 1.00 · 1.27 · 2.64 |
| `audit.history` | rows already seen | 1,000 → 8,000 | O(1) | O(log n) | D counters at most; their counts' encodings lengthen as the counts grow, log in the rows | 0.86 · 0.93 · 1.26 · 1.24 |
| `hawkes.nodes` | nodes D, two decays | 1 → 8 | O(n^3) | O(n^2) | a row solves its p = 1 + 2D terms, p³; the state holds b, D·p, and the nodes' pairs | 21.80 · 1.00 · 13.18 · 2.04 |
| `hawkes.decays` | decays U, one node | 1 → 8 | O(n^3) | O(n) | a row solves its p = 1 + U terms, p³; the state holds 2U + 4 numbers | 15.03 · 1.00 · 2.75 · 1.12 |
| `hawkes.window` | window W rows with an event, two nodes and decays | 100 → 800 | O(1) | O(n) | a dropped row is taken back in O(D k), its block's sums formed once every W rows; W rows held, 8 (2 + D + k) bytes each | 0.97 · 0.76 · 7.69 · 6.75 |
| `hawkes.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | its running sums only | 1.00 · 1.00 · 1.00 · 1.00 |
| `garch.targets` | targets T, one series each | 1 → 8 | O(n) | O(n) | each target steps its own series and keeps its own parameters, information matrix and lags | 8.10 · 8.39 · 6.33 · 2.51 |
| `garch.truncation` | FIGARCH's lags M | 100 → 800 | O(n) | O(n) | a row is one pass of the M weights, their derivatives and the ring; the ring holds M squared returns | 3.18 · 0.97 · 6.35 · 3.30 |
| `garch.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the parameters, the information matrix and the lags only; the start's buffer is gone | 1.01 · 1.00 · 1.00 · 1.00 |
| `dcc.series` | series k, the asymmetric model learned | 2 → 16 | O(n^3) | O(n^2) | a row factors and inverts R and forms R⁻¹ ∂R for each of its three parameters, k³; the state holds Q, its two targets and three sensitivities, k² each | 66.00 · 1.00 · 32.89 · 7.08 |
| `dcc.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the targets, Q, its sensitivities and the information only; the start's buffer is gone | 0.99 · 1.00 · 1.00 · 1.00 |
| `realized.targets` | targets T, one series each | 1 → 8 | O(n) | O(n) | each target adds its terms to its own seven compensated sums and keeps its last returns | 6.94 · 1.00 · 5.80 · 2.26 |
| `realized.window` | window W rows, one series | 100 → 800 | O(1) | O(n) | a leaving row takes back its terms, its successor's product and triple; W rows held, 16 + 56 bytes each | 1.00 · 1.00 · 7.73 · 7.23 |
| `realized.lm_window` | Lee and Mykland's K, one series | 100 → 800 | O(1) | O(n) | one product into the ring and one out a row; K − 2 products held | 0.98 · 1.00 · 7.24 · 4.89 |
| `realized.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | its compensated sums and last returns only | 1.04 · 1.00 · 1.00 · 1.00 |
| `power_variation.targets` | targets T, one series each, three terms | 1 → 8 | O(n) | O(n) | each target adds its terms to its own compensated sums and keeps its rings of returns | 7.23 · 1.00 · 5.58 · 2.43 |
| `power_variation.bandwidth` | a centered Parzen sum's bandwidth H, one series | 10 → 80 | O(n) | O(n) | H products a row into the kernel sum's four sums; a ring of H + 1 returns | 3.17 · 1.00 · 2.44 · 1.57 |
| `power_variation.window` | window W rows, one series | 100 → 800 | O(1) | O(n) | a leaving row takes back the terms credited to its return; W rows held, 16 + 16 a sum bytes each | 0.99 · 1.00 · 7.81 · 7.34 |
| `power_variation.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | its compensated sums and rings only | 0.99 · 1.00 · 1.00 · 1.00 |
| `tdigest.targets` | targets T, a digest each | 1 → 8 | O(n) | O(n) | each target's digest is read from a merged copy and learns its own row | 8.05 · 7.99 · 7.68 · 4.97 |
| `tdigest.compression` | the compression δ | 50 → 400 | O(n^(5/4)) | O(n) | a row's read merges a copy of up to 8δ buffered rows into δ + 1 centroids, sorting them: O(δ log δ); the state holds both | 10.34 · 1.13 · 6.63 · 6.89 |
| `tdigest.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the centroids are at most δ + 1 and the buffer at most 8δ rows, whatever the stream's length | 1.02 · 1.00 · 1.02 · 1.00 |
| `ddsketch.targets` | targets T, a sketch each | 1 → 8 | O(n) | O(n) | each target's live buckets are walked for its levels and tail means, and learn its own row | 2.41 · 4.49 · 1.76 · 1.63 |
| `ddsketch.window` | a row window W | 100 → 800 | O(log n) | O(n) | a row walks the window's live buckets, which grow with the range its rows span; the ring holds W rows, 8 + 4 bytes each | 2.51 · 1.00 · 5.64 · 4.10 |
| `ddsketch.history` | rows already seen | 1,000 → 8,000 | O(log n) | O(log n) | the live buckets are the values' distinct ones, which an unbounded stream's widening range adds as the log of its rows | 1.47 · 1.00 · 1.24 · 1.30 |
| `isotonic.window` | a row window W | 100 → 800 | O(n) | O(n) | a row moves the sorted rows past its own and runs pool-adjacent-violators again over the points of the fit's blocks it touches, and a leaving row the same; the ring and the sorted rows hold W rows | 6.04 · 1.00 · 7.85 · 6.98 |
| `isotonic.targets` | targets T, a fit each | 1 → 8 | O(n) | O(n) | each target keeps its own sorted rows and repairs its own fit | 7.57 · 1.00 · 5.59 · 4.68 |
| `isotonic.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | a window of 100 rows holds the same rows at any age | 1.01 · 1.00 · 1.00 · 1.00 |
| `krls.atoms` | dictionary cap M (`max_atoms`), no decay | 8 → 64 | O(n^2) | O(n^2) | a row solves `L_D` and rotates the whitened Cholesky factor, M²; both triangles hold M² | 15.39 · 1.00 · 32.00 · 19.63 |
| `krls.k` | features k, M = 25 | 4 → 32 | O(n) | O(n) | kernel evaluations against M atoms read M·k; the dictionary holds M·k | 1.21 · 1.00 · 1.97 · 1.81 |
| `krls.window` | sliding window W rows | 16 → 128 | O(n^2) | O(n^2) | dropping the oldest row rotates `L_W` by Givens and adding the new extends it, W²; `L_W` holds W² | 26.60 · 1.00 · 36.76 · 26.29 |
| `krls.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | dictionary capped at M = 32: nothing grows with the stream | 1.00 · 1.00 · 1.00 · 1.00 |
| `dependence.k` | features k (MI + Miller-Madow + Kendall) | 2 → 16 | O(n) | O(n) | each feature keeps its own joint table and Kendall counters with each target | 3.40 · 1.00 · 5.30 · 3.97 |
| `dependence.window` | a row window W (MI + Miller-Madow + Kendall) | 50 → 400 | O(n) | O(n) | each enter and leave updates Kendall counts across the window in O(W) and holds W rows in the ring | 4.85 · 1.00 · 4.27 · 2.84 |
| `dependence.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | a window of 100 rows holds the same state and cost at any age | 1.00 · 1.00 · 1.00 · 1.00 |
| `bandit.arms` | arms K | 2 → 16 | O(n) | O(n) | each row reads every arm through its Cholesky factor at the row's decay; per arm `D`, `d` and the factor | 4.44 · 1.00 · 6.76 · 3.07 |
| `bandit.k` | features k | 4 → 32 | O(n^3) | O(n^2) | under a decay each row factors every arm's `ridge I + g D` afresh, k³ (k² an arm without a decay); the state holds k² per arm | 13.61 · 1.00 · 21.70 · 7.85 |
| `bandit.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | per-arm sums and factors only | 1.00 · 1.00 · 1.00 · 1.00 |
| `half_space_trees.n_trees` | trees T, height 6 | 4 → 32 | O(n) | O(n) | each row descends T trees of fixed depth; two mass arrays per tree | 6.61 · 1.00 · 7.79 · 6.62 |
| `half_space_trees.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | fixed-size mass arrays only; splits are rebuilt from seed | 1.01 · 1.00 · 1.00 · 1.00 |
| `random_cut_forest.n_trees` | trees T, size 64 | 4 → 32 | O(n) | O(n) | each row scores, inserts and evicts across T trees; T trees held | 7.78 · 1.00 · 7.48 · 7.35 |
| `random_cut_forest.tree_size` | tree size S, 16 trees | 32 → 256 | O(n) | O(n) | expected depth grows logarithmically, bounded by S; each tree holds at most S points | 1.76 · 1.00 · 8.35 · 7.50 |
| `random_cut_forest.history` | rows already seen | 1,000 → 8,000 | O(1) | O(1) | FIFO ring caps each tree at tree_size points | 1.00 · 1.00 · 1.00 · 1.00 |
| `bank.groups_seen` (CI) | groups seen G (a block over 50 of them) | 250 → 2,000 | O(1) | O(n) | a row touches its group's state alone; a state a group | 1.03 · 1.00 · 7.99 · 7.14 |
| `bank.groups_seen_per_call` (CI) | groups seen G, calls of four rows to one group each | 1,000 → 8,000 | O(1) | O(n) | a call finds each group's state by key and collects only their readiness warnings; a state per group | 1.00 · 1.00 · 7.98 · 7.33 |
| `bank.specs` (CI) | specs S, one set of columns | 1 → 8 | O(n) | O(n) | each spec steps its model, S | 8.28 · 7.67 · 7.80 · 7.23 |
| `bank.specs_wide` | specs S from 8 to 64 | 8 → 64 | O(n) | O(n) | S | 7.88 · 7.95 · 7.98 · 7.93 |
| `bank.specs_distinct` (CI) | specs S, each its own columns | 1 → 8 | O(n) | O(n) | S, the columns looked up a spec | 8.29 · 7.77 · 7.81 · 7.23 |
| `bank.specs_distinct_wide` | specs S from 8 to 64, each its own columns | 8 → 64 | O(n) | O(n) | S | 7.98 · 7.95 · 7.98 · 7.94 |
| `bank.specs_mixed` (CI) | copies of a mix of five kinds | 1 → 8 | O(n) | O(n) | S | 7.87 · 7.75 · 7.97 · 7.92 |
| `bank.specs_per_call` (CI) | specs S, calls of four rows | 1 → 8 | O(n) | O(n) | what a call costs a spec (its columns, its output) is linear in S | 4.32 · 6.04 · 7.80 · 7.27 |
| `bank.specs_per_call_wide` | specs S from 8 to 64, calls of four rows | 8 → 64 | O(n) | O(n) | S | 7.24 · 7.64 · 7.98 · 7.62 |
| `bank.k` | features k (ewridge) | 4 → 32 | O(n^2) | O(n^2) | the model's k², and k columns extracted | 14.85 · 1.08 · 4.39 · 1.64 |
| `bank.targets` | targets T (ewridge) | 1 → 8 | O(n) | O(n) | T | 2.37 · 1.41 · 1.88 · 1.52 |
| `bank.chunk_rows` | rows a call | 64 → 512 | O(1) | O(1) | a call's fixed cost is shared by its rows; a row's own cost does not grow | 0.72 · 0.34 · 1.00 · 0.65 |
| `bank.chunk_rows_long` (CI) | rows a call, across the 4,096 rows from which a call's columns are read through the pool | 1,024 → 8,192 | O(1) | O(1) | the same rows as eight calls or as one; nothing a row does scans the call's other rows | 0.78 · 0.13 · 1.00 · 1.00 |
| `bank.history` (CI) | rows already seen | 1,000 → 8,000 | O(1) | O(1) | the state only | 0.96 · 0.85 · 1.00 · 1.00 |
| `bank.embargo` (CI) | embargo E clock units | 125 → 1,000 | O(1) | O(n) | a row is held once and released once; E/step rows held | 1.02 · 1.02 · 6.79 · 5.11 |
| `bank.label_clock` (CI) | the delay D from a row's clock to its `label_clock` | 125 → 1,000 | O(n) | O(n) | each row's `label_clock` is its clock plus a delay of up to 2D, so a row is placed among the held rows in `label_clock` order by moving the shorter side of the buffer, linear in the rows held; D/step rows held | 1.09 · 1.02 · 6.81 · 5.18 |
| `bank.formula_window` (CI) | a target's window W ahead | 125 → 1,000 | O(1) | O(n) | a row waits for its window once; W/step rows held | 0.99 · 0.99 · 7.44 · 3.31 |
| `bank.ljung_box_lags` | Ljung-Box lags L | 2 → 16 | O(n) | O(n) | the residual's autocorrelations at L lags | 1.07 · 1.00 · 1.12 · 1.03 |
| `bank.robust_se_lags` | Newey-West lags L | 1 → 8 | O(n) | O(n) | L lagged scores | 1.17 · 1.01 · 1.37 · 1.08 |
| `bank.resid_quantiles` | residual quantiles Q | 1 → 8 | O(n) | O(n) | a sketch a quantile | 1.14 · 1.03 · 1.02 · 1.09 |
| `runner.rows` | rows in the run | 4,096 → 32,768 | O(1) | O(1) | the run streams: a chunk at a time, whatever the rows behind or ahead | 1.01 · 0.99 · 1.01 · 1.00 |
| `runner.specs` | specs S, calls of 1,024 rows | 1 → 8 | O(n) | O(n) | S | 7.88 · 7.72 · 7.80 · 4.99 |
| `runner.specs_per_call` | specs S from 16 to 128, calls of 16 rows | 16 → 128 | O(n) | O(n) | a call's output a spec, S: the chunk's columns and the specs' outputs are joined in one pass over their names | 7.75 · 7.79 · 7.99 · 7.81 |
| `windows.groups` | groups G, rows in turn over all | 1,000 → 8,000 | O(1) | O(n) | a row touches its group's sums; a state a group | 0.82 · 1.06 · 7.48 · 7.89 |
| `windows.groups_seen` (CI) | groups seen G (a block over 50) | 1,000 → 8,000 | O(1) | O(n) | a row resolves its own group; a state a group | 0.98 · 0.99 · 7.96 · 7.86 |
| `windows.rows_held` (CI) | groups G, a pass over all at one stamp a block | 1,000 → 8,000 | O(1) | O(n) | each row is held until the next stamp, then resolved once; a block is a pass of G rows, so CI's count of a block is linear in G | 1.04 · 0.13 · 8.01 · 7.97 |
| `windows.kernels` (CI) | kernels K | 1 → 8 | O(n) | O(n) | each kernel's queue a row | 2.98 · 2.25 · 2.42 · 2.58 |
| `windows.operators` | operators O on one kernel | 1 → 8 | O(n) | O(n) | each operator's sums a row | 2.61 · 3.06 · 2.42 · 4.04 |
| `windows.window_mean` (CI) | window W clock units | 1,250 → 10,000 | O(1) | O(n) | a row enters and leaves the queue once, O(1) amortized; W/step rows held | 0.90 · 1.00 · 7.74 · 6.92 |
| `windows.window_var` | window W, ewm_var | 1,250 → 10,000 | O(1) | O(n) | as the mean | 0.89 · 1.00 · 7.78 · 7.17 |
| `windows.window_quantile` | window W, ewm_quantile | 1,250 → 10,000 | O(log n) | O(n) | the window's sketch, log W | 1.08 · 0.93 · 6.33 · 6.68 |
| `windows.forward` | window W ahead, `ewm_mean(..., reverse=True)` | 1,250 → 10,000 | O(1) | O(n) | as the backward mean | 0.94 · 1.03 · 7.81 · 7.41 |
| `windows.history` (CI) | rows already seen | 1,000 → 8,000 | O(1) | O(1) | running sums only | 1.01 · 1.00 · 1.00 · 1.00 |
| `refresh.series` | series m | 2 → 16 | O(n) | O(n) | a tick updates its series; a point checks one counter | 0.83 · 0.40 · 3.22 · 1.42 |
| `refresh.pairs` | series m, pairs | 8 → 64 | O(n) | O(n^2) | a tick updates its m−1 pairs; m² pairs held | 10.45 · 8.96 · 67.43 · 43.77 |
| `refresh.groups` (CI) | groups G | 100 → 800 | O(1) | O(n) | a tick touches its group | 1.01 · 1.00 · 8.05 · 7.70 |
| `refresh.history` (CI) | ticks already seen | 1,000 → 8,000 | O(1) | O(1) | the grid's last values only | 1.00 · 1.00 · 1.00 · 1.00 |
| `refresh.age_groups` | groups G, with `age=True` | 100 → 800 | O(1) | O(n) | a tick touches its group; the clock of each series' last tick a group | 0.99 · 1.00 · 8.03 · 7.76 |
| `refresh.age_history` | ticks already seen, with `age=True` | 1,000 → 8,000 | O(1) | O(1) | one clock a series, since the last point | 0.98 · 1.00 · 1.00 · 1.00 |
| `merge.carry_groups` | groups G, two columns carried | 100 → 800 | O(1) | O(n) | a pull gathers the values its groups read and appends those they end on, whatever the groups; one value a column a group | 1.06 · 1.06 · 8.03 · 6.42 |
| `merge.carry_history` | rows already merged, two columns carried | 1,000 → 8,000 | O(1) | O(1) | the values a column's store holds are gathered down to the groups' once past twice their number | 1.00 · 1.00 · 1.00 · 1.00 |
| `gbdt.history` | rows offered | 10,000 → 80,000 | O(1) | O(1) | a priority sample: a row is kept or not by its hash, the heap holds the sample | 0.53 · 0.83 · 1.00 · 1.00 |
| `gbdt.sample` | sample size N | 1,000 → 8,000 | O(log n) | O(n) | a heap of N, log N; N rows kept | 1.90 · 1.01 · 8.00 · 7.30 |

Surfaces and dimensions covered outside the 169 cells, along with where each is enforced or why no dedicated cell is needed:

| surface | the size | a row's work | state | held by, or why |
|---|---|---|---|---|
| `lasso`, `marginal`, `ew_class` under `window_size` | the window | O(1) | grows with the snapshots the window keeps | shares the snapshot machinery checked by `ewridge.window` and `ew_cov.window` |
| `ewridge` with `session_shrink` | rows seen | O(1) | O(1) | maintains a second set of running sums with the same per-row step |
| `micro`'s pruning | micro-clusters `m` | O(m²) once a `prune_every`, O(m) a row amortized | O(m) | `micro.max_clusters` checks the amortized per-row work |
| `kmeans`'s seeding | the warm-up's rows | O(rows·k) once, at seeding | O(warm_rows·p), freed after | runs once per spec and group before each cell's measured block |
| `rcov` at a block's close | the block's rows | O(n·H·k²) once a close | the block's rows | triggers once per block close; `rcov.block_rows` checks the accumulation rows |
| the clock | rows seen | O(1) | O(1) | `clock_float` and `clock_temporal` budget cases count a fixed block |
| the bank's `predict` | as `fit_predict`'s | as `fit_predict`'s | unchanged by a call | same column extraction and model evaluation without learning |
| `Bank::fit_predict` with groups that close | groups open | O(1) a row | O(groups open) | closing a group drops its state; `bank.groups_seen` checks open groups |
| the Polars reader behind `LazyFrame.rheon.fit_predict` | specs; rows | O(specs); O(1) | the bank's | `tests/test_scaling.py`, by time |
| the chunked `ModelBank.fit_predict` | specs, at large and small calls | O(specs) | the bank's | `tests/test_scaling.py`, by time |
| the gradient-boosted-tree helper's build (internal) | rows | O(1) a row in the sample | O(sample) in the sample; O(rows) in XGBoost's and LightGBM's own matrices | those libraries bin every row by design; sampling is checked by `gbdt.history` and `gbdt.sample` |

### Specs on one stream

**Per-row and per-call work grows linearly with spec count, whether specs share columns or read distinct columns.** Eight spec cells enforce this from 1 to 8 specs and from 8 to 64 specs:

| the specs | cells |
|---|---|
| over one shared set of columns | `bank.specs`, `bank.specs_wide` |
| over distinct columns per spec | `bank.specs_distinct`, `bank.specs_distinct_wide` |
| a mix of `ewridge`, `huber`, `ew_cov`, `kmeans`, and `bocpd` (five specs vs. forty) | `bank.specs_mixed` |
| four-row calls where per-call lookup and output assembly dominate | `bank.specs_per_call`, `bank.specs_per_call_wide` |

For 8× as many specs, native cells measure 4.32× to 8.29× in time and 6.04× to 7.95× in allocations. `bank.specs_per_call` sits lowest because per-call fixed overhead is amortized across more specs on four-row calls. Shared and distinct columns match within 3% (`bank.specs` vs. `bank.specs_distinct`) because four-feature model steps dominate column lookup time. Python wrappers (`tests/test_scaling.py`) show matching ratios: 5.4× to 7.2× for 8× specs through the lazy query reader and chunked `ModelBank`, and 4.9× on 4-row and 16-row calls where per-call overhead is larger.

**Bank threads divide specs across cores (one spec per unit of parallel work), so speedup is capped by the slowest spec and serial call overhead.** The benchmark times 16 calls of 4,096 rows after warm-up using the least of three runs of `cargo run --profile dev-wheel -p rheon-bench --example spec_threads` (built without LTO). Measured on 2026-11-05 at load average 9.8 to 11.3 on 14 cores:

| specs | kind | 1 thread (ms) | 4 threads | 8 threads | speed-up at 4 | at 8 |
|---|---|---|---|---|---|---|
| 1 | `ewridge` | 15.9 | 16.0 | 17.4 | 0.99x | 0.92x |
| 8 | `ewridge` | 122.5 | 39.5 | 34.4 | 3.11x | 3.56x |
| 64 | `ewridge` | 1,030.6 | 310.4 | 220.5 | 3.32x | 4.67x |
| 5 | the mix of five | 133.0 | 97.3 | 90.9 | 1.37x | 1.46x |
| 40 | the mix of five | 1,091.3 | 318.5 | 243.1 | 3.43x | 4.49x |

Three patterns emerge from these timings (none enforced by tests). First, one spec gains nothing from extra threads because its rows run sequentially. Second, five heterogeneous specs gain only 1.4× on four threads because the slowest specs (`bocpd` and `huber`, each several times slower per row than `ewridge`) gate completion. Third, eight or more specs reach 3.1× to 3.4× at 4 threads and 3.6× to 4.7× at 8 threads, bounded by serial extraction, output assembly, and host load.

### What the table holds

**Six cells guard four specific implementations that keep asymptotic complexity at its declared bound, so removing any of them fails its cells.** All six read at their declared bounds in [The table](#the-table):

| cell | declared | what keeps it there |
|---|---|---|
| `runner.specs_per_call` | O(specs) a call | the command line attaches all spec output columns in one pass over column names (`with_columns` in `crates/rheon-polars/src/runner.rs`), avoiding repeated schema rebuilds |
| `hmm.k`, `ew_class.k_diag` | O(k) under `covariance_type="diag"` | diagonal states and classes store `k` variances directly (`EwCovDiag`, `crates/rheon-core/src/ewcov/diag.rs`), along with diagonal window snapshots, touching no off-diagonal entries |
| `corrchange.window`, `corrchange.window_crit` | O(1) a row in `window_rows` | windows merge block summaries of `⌈k/2⌉ + 3` rows (count, anchor row, mean offset, and centered co-moments) via Chan, Golub, and LeVeque's pairwise rule without subtracting departing rows (`crates/rheon-core/src/window_moments.rs`). Prefix and suffix sums cover full blocks, so each row reads only the two window ends |
| `bank.groups_seen_per_call` | O(1) a call in the groups seen | each spec stores group states in an index map; a call borrows only the chunk's active groups and collects readiness warnings from those groups alone |

A `corrchange` window shorter than four blocks reads its rows directly at no extra asymptotic cost. Permutation draws add a separate `O(n_perm · window_rows · k²)` step per redraw. Because `permute_every_rows` defaults to `window_rows`, amortized permutation work stays `O(n_perm · k²)` per row.

Four cells declare higher complexity than a naive guess because the algorithm itself requires it:

| cell | from | to | why |
|---|---|---|---|
| `rcov.k` | O(k) | O(k²) | each kernel lag adds a `k×k` outer product, as documented for `rcov` |
| `rcov.block_rows` | O(1) | O(n^(3/5)) | automatic bandwidth sets ring depth to `c·block_rows^(3/5)` lags, all read per row |
| `audit.history`, its saved state | O(1) | O(log rows) | msgpack integer encodings lengthen logarithmically as counts grow, while heap stays flat |
| `bank.label_clock` | O(1) | O(n) in the delay D | inserting a row in `label_clock` order shifts the shorter half of the `D/step` held buffer |
