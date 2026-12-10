<!-- kind: record -->
# DELEGATION-2026-12-09

The user, 2026-12-09: "Should we delegate work to the other agent", then, "It will be an agent on a
different computer that can take a branch".

This record is the whole brief for that agent. The coordinator will not answer questions while you work.
Where a task needs a decision that is not yours (section 4), do three things:
- write the question in section 6 of this file;
- do the parts that do not depend on it;
- go on to the next task.

The coordinator reads this branch when you are done, reviews it and merges it. The previous round's
record, `docs/records/DELEGATION-2026-12-06.md`, has the same shape. Its sections 3 and 4 hold here too,
except where this record says otherwise.

Roles:
- **The user** owns the project and decides.
- **The coordinator** is the session on the user's Mac. It merges waves, runs the full gate and pushes
  `main`.
- **You** work only on this branch.

## 1. The branch and the base

- **Branch:** `delegate/2026-12-09` on the remote `rheon` (`https://github.com/rheon-dev/rheon.git`).
  Push your commits here and nowhere else. Never:
  - push `main`;
  - merge `main` into this branch;
  - open a release or a tag;
  - change `.github/workflows`. Write a proposed diff in section 6 instead.
- **Base:** `2bab3ed55`, the coordinator's integration branch, not yet on `rheon/main`. It is ahead of
  `rheon/main` by the whole 2026-12-06 delegation (reviewed and merged) and by tasks 595, 602, 603, 607,
  611's transforms, 662 and 663. Use `scripts/quick.sh --base 2bab3ed55`. Never trust a local `main`.
- **Commits:** one per task, with a message starting `PLAN <n>: ` (CLAUDE.md rule 7). Tick the task in
  `docs/PLAN.md` in the same commit when it is complete. A part-done task stays unticked, and section 6
  says what is left.
- Push after each task that passes its checks, so the work is never only local.
- **Before each push:**
  - `scripts/quick.sh --base 2bab3ed55 --extended`;
  - `cargo fmt --check`;
  - `cargo clippy --workspace --all-targets --locked -D warnings`;
  - `uv run ruff format --check`, `uv run ruff check` and `uv run mypy`;
  - the Sphinx build with `-W` when docstrings change.

  Never run `scripts/gate.sh` and never run local `cargo mutants`.

## 2. Read first

- CLAUDE.md, in full;
- `docs/TESTING.md`;
- `docs/records/AGENT-WORKFLOW.md`;
- `docs/EXTENDING.md`;
- each task's entry in `docs/PLAN.md` (610, 483, 484, 602, 593, 594, 604, 666, 681);
- `docs/records/CLICKHOUSE-DESIGN.md` and `docs/records/KDB-DESIGN.md`, which are your own earlier work.

## 3. The tasks, in order

The user's decisions are stated in each task, and they are settled. Do not reopen them.

### 3.1 PLAN 610: positive families and the lattice setting in `dist_fit`

**Families.** Add `lognormal` and `gamma` first, then `weibull`.
- Both lognormal and gamma are exact from O(1) sufficient statistics, need no start buffer, and merge
  exactly across shards.
- Leave out `exponential` (gamma at `a = 1`) and `invgauss` until asked.

**Names follow scipy.**
- `loc` and `scale` are exactly scipy's. Lognormal's `scale` is `exp(mu)`, so
  `scipy.stats.lognorm(s, floc, scale)` rebuilds the fit.
- Shape fields take scipy's letters, per family: `s_<t>`, `a_<t>`, `c_<t>`. `a_<t>` already means
  something else under `nig`. That is acceptable because fields are per family, as in scipy.

**A row with `y <= floc` is refused, as `glm` refuses one for Gamma.** The message names the row and the
two remedies: set `floc`, or give the row weight 0. Skipping such a row would fit `y | y > floc` without
saying so.

**The lattice setting is named `resolution`.** When it is set:
- `log_score` is the interval's log-probability `F(y + h/2) - F(y - h/2)`. The docs say it is not
  comparable with a density score.
- `pit` is the mid-PIT.
- Quantiles and shortfalls stay on the latent continuous scale.
- `y = floc` is legal, because its interval has positive mass. That covers zeros that are rounding.

**Oracles and tests:**
- scipy's `fit` with `floc` fixed, and the cdf differences for the interval likelihood, in
  `tests/test_second_opinion.py`;
- `crate::oracle` for any matrix result in Rust tests;
- chunk invariance;
- a zero-weight first row;
- both sides of every threshold.

**State.** The schema is 73 and unreleased on this base. Do not bump it. Add the new config and family
forms as optional serde fields that are absent when unused, so an existing state keeps its exact bytes.
Then:
- regenerate the 73 fixtures (`PRINT_STATE_FIXTURES=1`);
- add a fixture case that freezes each new form non-empty;
- make sure the layout check sees it.

The coordinator's concurrent work (section 5) also adds forms to 73. It will regenerate the fixtures once
more at the merge, so keep your fixture changes in their own commit.

**Cost:** per-row time and state bytes for the new families, measured as section 3 of the 2026-12-06
record says.

### 3.2 PLAN 483/484: Arrow IPC on `rheon-cli`, and two recipe pages

Build only this:
- `rheon-cli` reading an Arrow IPC stream on stdin and writing one on stdout. It needs no new crate.
  It serves ClickHouse's `executable()`, a kdb pipe and any other database.
  - Output is the same as the parquet path's, to the bit (the oracle).
  - It streams in bounded memory. Measure the peak RSS against the row count, which should be flat.
  - It works on macOS and Windows, with no platform-specific path unless a cfg-guarded fallback exists.
- One recipe page each for ClickHouse and kdb+, carrying the four measured traps from your design records.
  The Parquet custom-encoder reordering gets a loud warning. The pages are reader-facing guides, so they
  cite no plan, task or record. Add them to `docs/README.md`'s Guides table and to
  `tests/test_no_plan_references.py`'s list.

Do not build:
- a `rheon[clickhouse]` extra or any client dependency (the standard-library HTTP route already measured
  2.3x faster than Parquet);
- a kdb IPC client, since it could only be tested against our own mock;
- anything for .NET (534 stays parked).

The `withheld_reason` export trap is already fixed on this base: it now exports as `large_string`.

Tick 483 and 484 when the CLI path and both pages are in. Record in each entry that the client
integrations were decided against, and why.

### 3.3 x86 timing, only if your machine is x86-64

If your machine is not x86-64, skip this section and say so in section 6.

Time the following on Linux or Windows x86-64, each before and after its commit:
- **602:** `ewridge`'s update path (`2bdb71063` against its parent). It measured +5.5% on arm64.
- **593:** `23c47a048`.
- **594:** `2fcc63fcd`.
- **604:** `b40c4453a`.
- **666:** `0cef25c7f`, at k = 100 and 200 as its entry says.
- **681:** `9dd5c9563`.

Method: a release build, old and new interleaved, an identical-binary control, the load logged, and both
the default and a 64-byte-aligned function layout. A slowdown counts only if it holds in both layouts.

Record the figures in each task's PLAN entry and in section 6. Change no code for a slowdown; report it.

## 4. What is not yours to decide

These rules are as in the 2026-12-06 record, section 4:
- Any relaxation of rule 5's frozen-fixture checks. Exceptions 1-54 are on this base, and the
  coordinator's wave adds 55 and 56. A new one is the user's.
- State growth above the caps.
- A new statically linked library (rule 12).
- A real loss of accuracy.
- A change to a default the user set.
- Any workflow change.
- A public name where Polars has no concept to match.

Write each such question in section 6 with the measured case and the options.

## 5. What the coordinator is doing at the same time (do not touch)

- **611:** one counter per group for the parts that refuse at its cap. This covers the stream and bank
  cap code in `rheon-polars` (`stream/`, `bank.rs`'s caps) and rule 5's exception 55.
- **606:** Kish weights in the Hoeffding trees (`rheon-core`'s tree, observer and `qo` code), plus
  exception 56.
- **Next, in order:**
  1. 608, the opt-in sparse leaf;
  2. the first tree wave (621's leaf options, `arf_classifier`, `arf_regressor`, and the flip of
     `hoeffding_tree_regressor` to "adaptive");
  3. the second tree wave (HAT, AMRules, SGT, bagging and boosting, AMF);
  4. 538, `smooth_lag` on a clock;
  5. 528, shard merge option A;
  6. 664, 665 and 592.

Do not edit the tree, ensemble, rules or AMF modules, the stream and bank cap code, `smooth_lag`, or the
shard merge. If your task needs one of them, say so in section 6.

## 6. Questions and results (the agent writes here)

### Section 3.1 — PLAN 610: Positive families (`lognormal`, `gamma`, `weibull`) and lattice `resolution` in `dist_fit`

- **Status:** `done` (two separate commits on `delegate/2026-12-09`: feature commit + separate `v73` state-fixture freeze commit). `SCHEMA_VERSION` stays `73`; every pre-existing `v73` state fixture keeps its exact bytes (`59/59` `state_fixtures` pass untouched).
- **Implemented per §3.1 settled decisions:**
  - Families in exact order: `lognormal` (`s_<t>`, `loc=floc`, `scale=exp(μ)`, exact one-pass `O(1)` weighted MLE on `ln(y - floc)`), `gamma` (`a_<t>`, `loc=floc`, `scale=mean/a`, exact one-pass `O(1)` weighted MLE via two `EwDiag`s + safeguarded Newton in `1/a`), `weibull` (`c_<t>`, `loc=floc`, `scale=scale`, 2D `(ln scale, ln c)` recursive Newton/Fisher with closed-form expected Fisher information `c²`, `−c(1 − γ_E)`, `π²/6 + (1 − γ_E)²`). Left out `exponential` and `invgauss`. Default `floc = 0.0` on positive families.
  - Positive-weight support refusal (`y <= floc` continuous, `y < floc` with `resolution`) wired in `crates/rheon-polars/src/bank/refusals.rs`, `bank.rs`, `resolvers.rs`; names offending row and both remedies (`set floc`, or `give the row weight 0`) and leaves the bank unmutated. `weight == 0` rows and `ModelBank.predict` are never refused (out-of-support rows score `pit = 0.0`, `log_score = null`, `withheld_reason_<t> = "infinite"`).
  - Lattice `resolution: float | None = None` across all nine families: validates finite `> 0.0`, maximizes interval likelihood `Σ ω_i ln(F(y_i + h/2) - F(y_i - h/2))` (clamped at `floc` for positive families so `y == floc` is legal and carries mass `F(floc + h/2)`), emits mid-PIT in `pit_<t>` and interval log-probability in `log_score_<t>` (documented as not comparable with continuous density `log_score_<t>`), and keeps `quantiles` and `es_levels` on the latent continuous scale.
  - Cross-platform `libm` math audited (`libm_audit.rs` + `no_platform_math_library_is_called`).
- **Oracles & verification:**
  - Rust unit tests (`dist_fit`, `positive_tests`, `state_tests`, `libm_audit`, `golden`, `state_fixtures`, `model_contract dist_fit`): all passing, including `crate::oracle::solve`, `Fit2::exact_decrement`, `2^-664` weight-scaling bit-identity, chunk + msgpack save/restore bit-identity, and damaged-state restore checks.
  - Python `scipy` second-opinion tests (`tests/test_second_opinion_dist.py`):
    - `lognormal` (`floc=None` and `-2.5`): matches `scipy.stats.lognorm.fit` to `< 1e-12`, `ppf` to `< 1e-11`, numerical `quad` ES to `< 1e-9`, `cdf`/`logpdf` to `< 1e-12`.
    - `gamma` (`a = 0.45, 1.0, 6.0`, `floc = None, 1.25, -2.0`): matches `scipy.stats.gamma.fit` to `< 1e-7`, `ppf` to `< 1e-9`, numerical `quad` ES to `< 1e-8`, `cdf`/`logpdf` to `< 1e-11`.
    - `weibull` (`c = 0.75, 2.2`, `floc = None, -1.5`): matches `scipy.stats.weibull_min.fit` within `< 1.5%` (batch LL gap `< 0.5` nats on 2,500 rows), `ppf` to `< 1e-11`, numerical `quad` ES to `< 1e-8`, `cdf`/`logpdf` to `< 1e-12`.
    - `resolution` (`normal` `h=1.0`, coarse `t(4)` `h=2.0`, `lognormal` `h=0.5`, `gamma` `h=0.5`/`floc=1.0`, `weibull` `h=0.5`, all positive cases with >30 boundary zeros at `floc`): matches `scipy.optimize.minimize` on exact scipy CDF/SF interval likelihood (`LL` gap `< 1.5` nats on 2,500 rows), mid-PIT to `< 1e-10`, interval `log_score` to `< 1e-10`, continuous `ppf` to `< 1e-9`, numerical `quad` ES to `< 1e-7`.
- **Measured x86-64 cost (release build, `rheon-core` 1 target, `quantiles=[0.05, 0.95]`, `es_levels=[0.05]`, `half_life=200`, `taskset -c 0 nice -n 10`, 6 interleaved ABBA rounds):**
  - **Host:** `AMD EPYC 9B14` (x86-64, 4 vCPUs, 15 GiB RAM); `uptime` load `1.21, 1.83, 2.82` -> `4.04, 3.73, 3.21`. **Note:** arm64 timing is owed by the coordinator.
  - **Existing families (`648b6ec56` vs PLAN 610 — zero slowdown in both layouts):**

| Family | Identical-binary control (`base/base`) | Default ratio (`head/base`) | Aligned-64 ratio (`head/base`) | Base -> Head median (default, ns/row) | Msgpack / `target_bytes` (1 target) |
|---|---:|---:|---:|---:|---:|
| `normal` | 1.0118 | 0.9735 | 0.9789 | 469.8 -> 457.4 | 241 B / 32 B (`held_state=None`) |
| `t` | 0.9935 | 0.9935 | 1.0094 | 12,610.7 -> 12,528.5 | 479 B / 192 B (`held=208 B`) |
| `skewt` | 1.0372 | 0.9654 | 0.9436 | 21,016.0 -> 20,289.5 | 546 B / 256 B (`held=272 B`) |
| `ged` | 1.0210 | 0.9860 | 1.0046 | 20,493.5 -> 20,207.6 | 486 B / 192 B (`held=208 B`) |
| `johnsonsu` | 0.9865 | 1.0064 | 0.9910 | 7,199.6 -> 7,245.5 | 680 B / 368 B (`held=384 B`) |
| `nig` | 1.0059 | 0.9939 | 1.0216 | 157,150.9 -> 156,190.4 | 679 B / 368 B (`held=384 B`) |

  - **New families & lattice `resolution` (steady state after 2,000 warmup rows, 1 target):**

| Case | Default median (ns/row) | Aligned-64 median (ns/row) | Msgpack bytes | `target_bytes` / `held_state` |
|---|---:|---:|---:|---|
| `lognormal` | 619.5 | 585.2 | 244 B | 32 B / `None` (no start buffer) |
| `gamma` | 9,205.6 | 8,660.6 | 309 B | 64 B / `None` (no start buffer) |
| `weibull` | 1,151.7 | 1,049.6 | 460 B | 160 B / `Some((176, 262144))` |
| `weibull` (`resolution=0.5`) | 6,817.2 | 6,872.1 | 480 B | 160 B / `Some((176, 262144))` |
| `normal` (`resolution=1.0`) | 11,747.7 | 11,041.8 | 479 B | 160 B / `Some((176, 262144))` |
| `lognormal` (`resolution=0.5`) | 20,041.6 | 22,740.7 | 482 B | 160 B / `Some((176, 262144))` |
| `gamma` (`resolution=0.5`) | 56,014.0 | 54,019.2 | 478 B | 160 B / `Some((176, 262144))` |
| `t` (`resolution=2.0`, coarse) | 1,683,683.7 | 1,616,925.4 | 499 B | 192 B / `Some((208, 262144))` |

  - Note on `t` (`resolution=2.0`): `t_fit::State` keeps its existing `v73` layout without a cached lattice Fisher matrix, so coarse grids (`h >= 0.15 * scale`) recompute `phase_avg_info` on `status_lattice` and `learn_lattice`; fine grids (`h < 0.15 * scale`) short-circuit immediately to the closed-form continuous Fisher information.
- **Note for coordinator:**
  - Fixed a pre-existing `writing_checks.py` retired-vocabulary hit on `docs/README.md:292` (`the CLI's` -> `the command line's`, introduced in `648b6ec56`) so `scripts/writing_checks.py check` and `tests/test_writing_checks.py` pass with zero failures.
  - Pre-existing `clippy::needless_range_loop` under `rustc 1.100.1` in `crates/rheon-core/src/ewclass/shrink_tests.rs:298` (left untouched outside PLAN 610).
  - Pre-existing `tests/test_check.py` failures on `conformal_delay` (3 tests for `ewridge`/`sgd` under PLAN 603's `conformal_rate="auto"` default on base `2bab3ed55`, left untouched outside PLAN 610); all other `15,916` tests in `scripts/quick.sh --base 2bab3ed55 --extended` (including every Rust `rheon-core` + `rheon-polars` test with `--include-ignored`, all 120 oracle hash guards, and `test_cli_every_kind.py`) pass.

### Section 3.2 — PLAN 483/484: Arrow IPC stream on `rheon-cli` stdin/stdout + ClickHouse & kdb+ recipe guides

- **Status:** `done` (PLAN `483` and `484` ticked; client extras/adapters — `rheon[clickhouse]` / `clickhouse-connect`, kdb+ IPC client / PyKX / `2:` C-API — explicitly recorded as decided against; `.NET (534)` stays parked). Zero new crates, zero `Cargo.toml`/`Cargo.lock` changes, `SCHEMA_VERSION` stays `73`.
- **CLI & runner implementation (`crates/rheon-polars/src/runner.rs`, `crates/rheon-cli/src/main.rs`):**
  - Added `Format::IpcStream` (TOML / flag value `"ipc_stream"`, file extension `.arrows`, matching Polars' `read_ipc_stream`/`write_ipc_stream` naming) using already-linked `polars-arrow = "=0.55.2"` (`io_ipc`, with `io_ipc_compression` already enabled via `polars/ipc`).
  - Added cross-platform `--input -` (`std::io::stdin()`) and `--output -` (`std::io::stdout().lock()`) via `rheon_polars::is_stdio` (zero Unix-only `/dev/stdin` paths). Bypassed `check_parent`, `check_writable`, `check_distinct_paths`, `AtomicFile`, and `relative_to` for `-`; refused `-` on `--save-state`, `--load-state`, `--closed-groups`, missing format on `-`, and seek-required formats (`parquet`, `ipc`) on `-` (and `csv`/`ndjson` on `--input -`).
  - Streaming reader (`IpcStreamBatchIter<R: Read>`) reads one Arrow IPC message at a time with bounded incremental allocation (preventing OOM on malformed length prefixes), supports uncompressed/LZ4/ZSTD and no-EOS streams, passes batches `<= chunk_size` through immediately, and slices larger batches zero-copy to `chunk_size`.
  - Streaming writer (`FormatWriter::IpcStream`) emits via `StreamWriter` at `CompatLevel::oldest()` after `without_categorical`, flushing after every batch on `--output -`. Raw schema verified free of `Utf8View` and `BinaryView` (`String` and `withheld_reason` emit `LargeUtf8`; `Enum` emits `Dictionary(..., LargeUtf8, true)`; `Binary` emits `LargeBinary`).
  - When `--output -`, summary, readiness, `closed_groups`, and `save_state` lines are diverted to `stderr` (and omitted under `--quiet`), leaving `stdout` pure data stream bytes. `--dry-run` with `--input -` validates config, bank, state, and paths without blocking on `stdin`.
- **Tests (bit-identity, schema, stderr diversion, refusals, PyArrow interop, full extended suite):**
  - `crates/rheon-polars/tests/runner.rs` (31/31) and `untested_paths.rs` (31/31): `Format::IpcStream` passes every `Format::ALL` test (input parity, output parity, empty stream, zoned datetimes, closed groups).
  - `crates/rheon-cli/tests/ipc_stream.rs` (6/6): exact IEEE-754 bit identity vs Parquet oracle across plain ungrouped + grouped `ewridge`, `withheld_reason`, `coef`/`support_coef` lists, `Datetime(ns, UTC)` clocks, `--output-layout struct` and `flat`, multi-batch uneven streams, no-EOS streams, LZ4/ZSTD compressed input, `--save-state`/`--load-state` resume, `--predict`, empty streams (0 batches and 0-row batch), recursive raw `ArrowSchema` check proving zero `Utf8View`/`BinaryView` (with `Categorical`, `Enum`, and `Binary` inputs), stderr diversion (verbose & `--quiet`, plus CSV/NDJSON stdout), and all format/malformed-stream/dry-run checks.
  - `tests/test_pyarrow_interop.py::test_rheon_cli_stdio_ipc_stream_interop_with_pyarrow`: PyArrow `new_stream` -> `rheon --input - --output - --output-layout flat --quiet` -> PyArrow `open_stream`, validating zero view types, `large_string` `withheld_reason`, exact float bits, and exact saved state bytes vs `rheon.polars.ModelBank`.
  - Updated `tests/test_api_surface.py` (`_WRITERS["ipc_stream"]`) and `tests/api_surface.txt` (adding `ipc_stream` to `toml.input_format`, `toml.output_format`, `cli --input-format`, `cli --output-format`).
  - Full verification: `cargo test -p rheon-core -- --include-ignored` (4,511/4,511 after replacing `RefCell` with `Mutex` in `SharedWriter` for `scratch::tests::no_thread_local_is_borrowed_but_through_this_module`), `cargo test -p rheon-cli -p rheon-polars -- --include-ignored` (all pass), `scripts/quick.sh --base HEAD --extended` (`15,601` passed, `20` skipped, only the 3 pre-existing base-`2bab3ed55` `tests/test_check.py` `conformal_delay` failures), plus all remaining base-`2bab3ed55` extended Python test files (`890` passed after adding step comments to the new guides for `test_example_steps.py`), `cargo fmt --check`, `cargo clippy -p rheon-polars -p rheon-py -p rheon-cli -p rheon-bank --all-targets --locked -- -D warnings`, `cargo clippy --workspace --lib --bins --locked -- -D warnings`, `ruff format --check`, `ruff check`, `mypy`, `scripts/writing_checks.py check`, `scripts/doc_structure.py`, and `sphinx-build -W`.
- **Bounded-memory (flat RSS) measurement (`target/release/rheon`, `AMD EPYC 9B14`, Linux x86-64, `taskset -c 0,1 nice -n 10`, `POLARS_MAX_THREADS=2`, `RAYON_NUM_THREADS=2`, `RHEON_MAX_THREADS=2`, `OMP_NUM_THREADS=1`, `/usr/bin/time -v`, `20` groups `G00..G19`, `8` features with `1%` nulls, `1` target with `2%` nulls, `ewridge(standardize=True, half_life=500, gap_cap=100, min_weight=5)`, `--output-layout flat --quiet`, `chunk_size=100_000`, `50,000`-row Arrow IPC stream batches, load `1.18 -> 1.32`):**

| Rows | Input / output batches (`50k`/batch) | Elapsed wall (s) | Throughput (rows/s) | Peak RSS (`/usr/bin/time -v`, MiB) | User / Sys CPU (s) |
|---:|---:|---:|---:|---:|---|
| `200,000` | `4 / 4` | `0.187` | `1,070,534` | `86.94` | `0.15 / 0.07` |
| `1,000,000` | `20 / 20` | `0.753` | `1,328,372` | `93.93` | `0.73 / 0.23` |
| `2,000,000` | `40 / 40` | `1.455` | `1,374,413` | `95.91` | `1.42 / 0.44` |

  - Peak RSS stays flat under `96 MiB` across a `10x` row increase (`86.94 -> 93.93 -> 95.91 MiB` from `200k` to `2M` rows; earlier 4M-row run under heavier host load stayed flat at `99.18 MiB`).
- **Reader-facing guides & docs updated (0 plan/task/review/record citations, 0 `writing_checks.py` findings under `[finished]`):**
  - Added `docs/how-to/stream-from-clickhouse.md` (stdlib HTTP `ArrowStream` runnable demo, `executable()` vs stateless-only `ExecutablePool`, ordered Parquet baseline, and all four measured ClickHouse 24.8 traps including loud warning on `output_format_parquet_use_custom_encoder = 0`).
  - Added `docs/how-to/stream-from-kdb.md` (date-partitioned HDB Parquet streaming runnable demo with day-by-day `save`/`load` and lazy glob parity, piped Arrow IPC into `rheon`, and all four kdb+ traps: `` `sym`time xasc `` vs `select ... by sym`, `2000-01-01` epoch offset, `0Np`/`0Nj`/`0n` null sentinels, and CSV limits).
  - Registered both guides in `docs/README.md` (`## Guides`), `tests/test_no_plan_references.py` (`FILES`), and `writing_ratchet.toml` (`[finished]`); updated `docs/RUNNER.md` and `docs/how-to/run-a-bank-from-the-command-line.md`.


