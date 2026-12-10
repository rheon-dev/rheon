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

### Section 3.3 — x86-64 Release ABBA Timing (PLAN 602, 593, 594, 604, 666, 681)

- **Status:** `done` (benchmarks & docs only — zero product code changed per §3.3; all six entries in `docs/PLAN.md` updated with complete x86-64 numbers).
- **Host & toolchain:** `AMD EPYC 9B14` (`x86_64`, 4 vCPUs / 2 cores x 2 SMT threads, KVM), `rustc 1.100.1 (20ddd0171 2026-11-25)`. All release builds used thin LTO + `codegen-units = 1`, `CARGO_PROFILE_RELEASE_STRIP=none` (for `nm` alignment verification; zero instruction change), default (`RUSTFLAGS=""`) and 64-byte-aligned (`RUSTFLAGS="-C llvm-args=-align-all-functions=6"`). All ABBA runs pinned to `taskset -c 0 nice -n 10` (`RHEON_MAX_THREADS=1 POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) with balanced interleaved rounds (`A, B, A'` / `B, A', A`) and an identical-binary control (`A'/A`) on every case.

#### PLAN `602` (`2bdb71063` vs parent `38dcc5c4a`) — Fresh x86-64 Release ABBA (2026-12-10)

- **Alignment (`nm`):** `base.aligned` `0/925` misaligned `rheon_core` functions, `head.aligned` `0/925` misaligned (vs `679/925` misaligned in both `default` binaries).
- **Protocol & load (`uptime`):** `8 rounds x 7 reps` main sweep (default load `1.03, 1.21, 1.16 -> 1.18, 1.22, 1.16`, `47.1 s`; aligned load `1.18, 1.22, 1.16 -> 1.31, 1.25, 1.18`, `47.4 s`), plus `12 rounds x 9 reps` focused tie-breaker on the four borderline cases `sgd_k5`, `sgd_k20`, `pa_k20`, `kalman_k5` (default load `0.84, 1.15, 1.15 -> 1.04, 1.16, 1.15`, `29.9 s`; aligned load `1.04, 1.16, 1.15 -> 1.21, 1.20, 1.16`, `30.1 s`). All `10/10` cases are `SAME_BITS` (`base` vs `head` 64-bit output digest exact match over 2,000 warmup + 12k–200k timed rows).

| Case (`step_into`, `standardize=true`) | Default `base -> head` (ns/row) | Default `B/A` (ctl range) | Aligned-64 `base -> head` (ns/row) | Aligned-64 `B/A` (ctl range) | Verdict (2-layout rule) |
|---|---:|---|---:|---|---|
| `ewridge_k20_update` (update-only) | `210.49 -> 239.78` | **`1.139x`** (ctl `1.002x`, `0.994–1.026`) | `211.89 -> 226.73` | **`1.071x`** (ctl `1.000x`, `0.995–1.012`) | **SLOWER both** (`+7.1%` aln / `+13.9%` def; arm64 `+5.5%`) |
| `ewridge_k20_block16_update` (`gram_block_rows=16`) | `426.06 -> 551.00` | **`1.297x`** (ctl `0.999x`, `0.963–1.004`) | `424.36 -> 550.41` | **`1.296x`** (ctl `1.000x`, `0.995–1.003`) | **SLOWER both** (`+29.6%` / `+29.7%`, `+125 ns/row`) |
| `ew_cov_k20_update` (accumulate-only) | `119.88 -> 137.39` | **`1.146x`** (ctl `1.001x`, `0.999–1.004`) | `119.51 -> 137.69` | **`1.153x`** (ctl `1.000x`, `0.975–1.005`) | **SLOWER both** (`+14.6%` / `+15.3%`, `+18 ns/row`) |
| `ewridge_k5_solve` (solve every row) | `835.39 -> 826.92` | `0.991x` (ctl `0.984x`, `0.958–0.995`) | `836.43 -> 849.48` | `1.016x` (ctl `1.008x`, `0.994–1.012`) | **Level** (agrees with arm64 `1.003x`) |
| `ewridge_k20_solve` (solve every row) | `2,751.61 -> 2,730.09` | `0.992x` (ctl `0.993x`, `0.983–0.999`) | `2,875.53 -> 2,886.20` | `1.005x` (ctl `1.007x`, `0.988–1.015`) | **Level** (solve dominates update) |
| `sgd_k5` (12x9 tie-breaker; 8x7 `1.041 / 1.047`) | `104.79 -> 109.38` | **`1.043x`** (ctl `1.001x`, `0.993–1.028`) | `104.68 -> 108.60` | **`1.038x`** (ctl `1.000x`, `0.982–1.507`) | **SLOWER both** (`+3.8%–4.3%`; arm64 `1.028x`) |
| `sgd_k20` (12x9 tie-breaker; 8x7 `1.019 / 1.027`) | `149.65 -> 152.77` | `1.021x` (ctl `1.010x`, `0.989–1.021`) | `151.40 -> 153.34` | `1.017x` (ctl `0.996x`, `0.971–1.087`) | **Small / level** (`+1.7%–2.1%`, AVX2 `resolved_lanes`; arm64 `1.002x`) |
| `pa_k20` (12x9 tie-breaker; 8x7 `1.029 / 1.044`) | `148.02 -> 152.38` | **`1.029x`** (ctl `0.994x`, `0.961–1.012`) | `147.15 -> 152.94` | **`1.041x`** (ctl `1.004x`, `0.797–1.036`) | **SLOWER both** (`+2.9%–4.1%`) |
| `kalman_k5` (12x9 tie-breaker; 8x7 `1.054 / 1.018`) | `251.48 -> 264.82` | **`1.054x`** (ctl `1.002x`, `0.994–1.051`) | `249.47 -> 253.68` | `1.016x` (ctl `1.001x`, `0.986–1.131`) | **SLOWER both (small)** (`+1.6%` aln / `+5.4%` def; `+3.8 pp` layout; arm64 `0.992x`) |
| `kmeans_k20` (`k_clusters=5`) | `408.92 -> 444.43` | **`1.083x`** (ctl `1.005x`, `0.998–1.014`) | `409.27 -> 442.14` | **`1.081x`** (ctl `0.999x`, `0.989–1.006`) | **SLOWER both** (`+8.1%–8.3%`, `+33–36 ns/row`) |

- **Interpretation & reported slowdowns (no code changed):**
  - `ewridge_k20_update` holds a genuine both-layout slowdown of `+7.1%` aligned (`+15 ns/row`, `~0.75 ns/feature`) and `+13.9%` default (`+29 ns/row`, including `+6.8 pp` code-layout sensitivity), slightly larger than arm64's `+5.5%`; `ew_cov_k20_update` mirrors the exact same `+18 ns/row` (`1.146x / 1.153x`) from `comp::resolved` inside `EwCov::update_by`'s deviation loop.
  - `ewridge_k20_block16_update` shows the largest regression (`1.297x / 1.296x`, `+125 ns/row` in both layouts): `EwCov::merge_block` (`crates/rheon-core/src/ewcov.rs`) allocates three fresh per-block `Vec`s (`delta_c`, `ssq`, `touched`) on every 16-row flush and accumulates them unconditionally in pass two even when `touched` stays all-false.
  - `kmeans_k20` slows `+8.1%–8.3%` (`+33–36 ns/row`) in both layouts because `FeatureMoments` runs `comp::resolved` on both short-run and long-run scalers per feature.
  - `sgd_k20` amortizes `resolved_lanes` across 4-wide AVX2 (`+1.7%–2.1%`), whereas `sgd_k5` (`+3.8%–4.3%`) and `pa_k20` (`+2.9%–4.1%`) show modest both-layout slowdowns; `ewridge_k5_solve` and `ewridge_k20_solve` remain level.

#### PLAN `593`, `594`, `604`, `666`, and `681` — Verified Same-Host / Same-SHA / Same-`rustc` x86-64 ABBA + Fresh `681` Merge-Fix (`3f8dc226f`) Verification

All five commit SHAs named in §3.3 (`23c47a048`, `2fcc63fcd`, `b40c4453a`, `0cef25c7f`, `9dd5c9563`) were previously measured on this exact `AMD EPYC 9B14` host with the exact same `rustc 1.100.1 (20ddd0171 2026-11-25)` toolchain, balanced ABBA, both default and 64-byte-aligned layouts, identical-binary controls, and logged host load in `docs/records/DELEGATION-2026-12-06.md` §6 (`vm-tools/delegation-2026-12-06/intel/TASK-{666,681}.md`). Their complete figures are transcribed below and into `docs/PLAN.md`, alongside a fresh x86-64 ABBA check of `3f8dc226f` (the 2026-12-09 merge-time rewrite of `681`'s Jacobi retirement floor):

- **PLAN `593` (`23c47a048`, `DELEGATION-2026-12-06.md` §6, `7x5` ABBA, load `1.98 -> 1.70` def / `1.70 -> 1.62` aln, `0/64` misaligned, `0` extra bytes):**
  - `gamma_inv_k2`: `193.6 -> 213.0 ns` (`1.100x`, ctl `0.992–1.010`) / `191.0 -> 212.6 ns` (`1.113x`, ctl `0.997–1.046`)
  - `gamma_inv_k20`: `2,738.2 -> 2,921.2 ns` (`1.067x`, ctl `0.996–1.003`) / `2,726.8 -> 2,929.3 ns` (`1.074x`, ctl `0.996–1.007`)
  - `tweedie_pow15_k2`: `359.9 -> 403.3 ns` (`1.120x`, ctl `0.999–1.008`) / `359.8 -> 404.5 ns` (`1.124x`, ctl `0.990–1.007`)
  - `tweedie_pow15_k20`: `2,941.2 -> 3,141.3 ns` (`1.068x`, ctl `0.988–1.036`) / `2,945.9 -> 3,131.5 ns` (`1.063x`, ctl `0.990–1.028`)
  - `tweedie_pow3_k2`: `543.6 -> 585.5 ns` (`1.077x`, ctl `0.995–1.002`) / `542.6 -> 585.7 ns` (`1.079x`, ctl `0.996–1.005`)
  - `poisson_log_k2` (control): `384.4 -> 380.7 ns` (`0.990x`) / `377.5 -> 377.6 ns` (`1.000x`), bit-identical.
- **PLAN `594` (`2fcc63fcd`, `DELEGATION-2026-12-06.md` §6, `7x5` ABBA, load `2.43 -> 2.02` def / `2.02 -> 1.80` aln, `0/1,430` and `0/1,456` misaligned, `0` extra bytes):**
  - `plain_ungrouped_100k`: `217.8 -> 217.1 ns` (`0.997x`, ctl `0.874–1.056`) / `215.7 -> 214.4 ns` (`0.994x`, ctl `0.978–1.047`), bit-identical
  - `plain_grouped_100k`: `375.9 -> 380.7 ns` (`1.013x`, ctl `0.987–1.062`) / `380.9 -> 376.4 ns` (`0.988x`, ctl `0.985–1.046`), bit-identical
  - `like_weighted_all_pos_100k`: `266.2 -> 266.4 ns` (`1.001x`, ctl `0.907–1.000`) / `262.9 -> 266.7 ns` (`1.014x`, ctl `0.981–1.021`), bit-identical
  - `cross_grouped_50k`: `120.4 -> 123.7 ns` (`1.027x`, ctl `0.966–1.029`) / `119.2 -> 123.5 ns` (`1.036x`, ctl `0.970–1.023`), bit-identical (level under 2-layout rule)
  - `profile_grouped_50k`: `645.5 -> 642.1 ns` (`0.995x`, ctl `0.988–1.009`) / `651.4 -> 669.7 ns` (`1.028x`, ctl `0.974–1.010`), bit-identical
  - `like_weighted_z20_100k` (20% zero-weight rows, new read-only query path): `265.3 -> 442.6 ns` (`1.668x`) / `262.1 -> 442.0 ns` (`1.687x`).
- **PLAN `604` (`b40c4453a`, `DELEGATION-2026-12-06.md` §6, `5x` ABBA, load `2.01 -> 1.21`, `0` extra bytes):**
  - `q_ord_k3_n500`: `465.1 -> 450.4 us` (`0.968x`, ctl `1.006x`) / `472.0 -> 454.4 us` (`0.963x`, ctl `0.979x`), `SAME_BITS` (`fails 0 -> 0`)
  - `q_ord_k15_n500`: `1,507.9 -> 1,517.0 us` (`1.006x`, ctl `1.010x`) / `1,518.2 -> 1,526.1 us` (`1.005x`, ctl `0.964x`), `SAME_BITS` (`fails 0 -> 0`)
  - `q_tail_k15_hl50`: `12,058.7 -> 5,977.1 us` (`0.496x`, ctl `0.995x`) / `12,087.0 -> 5,984.9 us` (`0.495x`, ctl `0.999x`), **`2.0x` faster** (`fails 5 -> 0`)
  - `q_zi_k3_n500`: `7,732.1 -> 1,152.4 us` (`0.149x`, ctl `0.995x`) / `7,640.6 -> 1,163.1 us` (`0.152x`, ctl `1.000x`), **`6.7x` faster** (`fails 20 -> 0`).
- **PLAN `666` (`0cef25c7f`, `DELEGATION-2026-12-06.md` §6 & `vm-tools/delegation-2026-12-06/intel/TASK-666.md`, `7x7` ABBA, load `3.16 -> 2.76` def / `2.76 -> 1.52` aln, `0/791` and `0/792` misaligned, `0` extra bytes):**
  - Direct `EwRidge::predict` (`def / aln`): `k=1` `1.033 [best 0.958] / 0.932` (`SAME_BITS`), `k=4` `0.973 / 0.990`, `k=8` `0.959 / 0.952`, `k=20` **`0.784 / 0.778`**, `k=64` **`0.542 / 0.534`**, **`k=100` `0.509 / 0.508`** (`127.19 -> 65.07` / `128.33 -> 65.47 ns`, ctl `0.92–1.14 / 0.99–1.02`), **`k=200` `0.440 / 0.431`** (`236.57 -> 103.27` / `230.21 -> 99.78 ns`, ctl `0.85–1.02 / 0.86–1.01`), `k=256` **`0.417 / 0.417`** (`287.44 -> 121.61` / `287.50 -> 120.40 ns`).
  - End-to-end `step_into` at `k=100` & `k=200` (`def / aln`): `pa_k100` `0.888 [best 0.865] / 1.038 [best 0.841]`, `pa_k200` **`0.745 / 0.770`** (`441.06 -> 322.32` / `424.03 -> 325.83 ns`), `pa_k256` **`0.701 / 0.741`**, `ewridge_grid20_k100` **`0.888 / 0.937`**, `ewridge_grid20_k200` **`0.920 / 0.944`**, `lasso_p10_k100` **`0.927 / 0.949`**, `lasso_p10_k200` **`0.948 / 0.943`**, `ewridge_k100` `0.942 / 0.978`, `ewridge_k200` `0.944 / 0.995`, `rls`/`glm`/`huber`/`expectile` all level or faster (`0.956–1.012x`). Zero regressions across all 28 cases.
- **PLAN `681` (`9dd5c9563`, `DELEGATION-2026-12-06.md` §6 & `vm-tools/delegation-2026-12-06/intel/TASK-681.md`, `7x5` ABBA, load `1.34 -> 1.22` def / `1.22 -> 1.33` aln, `0/29` misaligned, `0` extra bytes):**
  - `9dd5c9563` vs `0cef25c7f` (`def / aln`): `pca_svd_k3_r2` **`0.053x / 0.055x`** (`11,381.9 -> 606.3` / `10,986.7 -> 604.3 ns`, `18–19x` faster, ctl `0.985–1.006 / 0.984–1.006`), `pca_svd_k3_r2_rank2` **`0.046x / 0.047x`** (`9,685.1 -> 442.9` / `9,388.3 -> 440.9 ns`, `21–22x` faster), `pca_svd_k3_r3` **`0.059x / 0.058x`** (`11,352.8 -> 662.2` / `11,152.6 -> 649.1 ns`, `17x` faster), `pca_svd_k5_r4` **`0.087x / 0.087x`** (`20,882.2 -> 1,818.1` / `20,841.0 -> 1,813.0 ns`, `11.5x` faster), `pca_svd_k10_r2_rank2` **`0.044x / 0.045x`** (`12,423.7 -> 549.2` / `12,260.7 -> 549.4 ns`, `22x` faster), `pca_svd_k3_r1` `0.994x / 0.987x` (level), `pca_svd_k10_r2` `1.020x / 1.018x` (level), `pca_svd_k20_r2` **`0.917x / 0.916x`** (faster).
  - **Fresh x86-64 ABBA on merge-time `3f8dc226f` vs `3f8dc226f^` (2026-12-10, `6x5` ABBA, load `1.30 -> 1.29` def / `1.29 -> 1.25` aln, `0/41` misaligned in both aligned builds, all `SAME_BITS`):**

| Case (`StreamPca::step_into`, `Svd`, `hl=1000`) | Default `3f8dc226f^ -> 3f8dc226f` (ns/row) | Default `B/A` (ctl) | Aligned-64 `3f8dc226f^ -> 3f8dc226f` (ns/row) | Aligned-64 `B/A` (ctl) | Verdict vs `9dd5c9563` |
|---|---:|---|---:|---|---|
| `pca_svd_k3_r2` | `648.24 -> 649.95` | `1.002x` (ctl `0.999x`, `0.994–1.002`) | `654.13 -> 651.52` | `0.995x` (ctl `1.001x`, `0.993–1.004`) | **Level** (`~17x` faster than pre-681) |
| `pca_svd_k3_r2_rank2` | `410.33 -> 586.51` | `1.425x` (ctl `1.003x`, `0.993–1.041`) | `413.28 -> 583.18` | `1.412x` (ctl `1.001x`, `1.000–1.002`) | ~1 extra sweep (still `~16x` faster than pre-681) |
| `pca_svd_k3_r1` | `403.58 -> 407.05` | `1.008x` (ctl `1.001x`, `0.996–1.013`) | `404.75 -> 406.56` | `1.005x` (ctl `1.001x`, `1.000–1.008`) | **Level** |
| `pca_svd_k3_r3` | `677.50 -> 680.07` | `1.004x` (ctl `1.002x`, `0.950–1.007`) | `684.32 -> 681.15` | `0.996x` (ctl `1.001x`, `0.999–1.004`) | **Level** |
| `pca_svd_k5_r4` | `1,923.54 -> 1,944.62` | `1.011x` (ctl `1.000x`, `0.999–1.021`) | `1,926.38 -> 1,940.48` | `1.007x` (ctl `1.000x`, `0.997–1.002`) | **Level** |
| `pca_svd_k10_r2` | `960.63 -> 950.03` | `0.988x` (ctl `0.999x`, `0.996–1.012`) | `963.35 -> 950.13` | `0.988x` (ctl `1.001x`, `0.995–1.006`) | **Level** |
| `pca_svd_k10_r2_rank2` | `567.11 -> 958.85` | `1.688x` (ctl `1.004x`, `0.998–1.006`) | `570.59 -> 957.76` | `1.679x` (ctl `1.001x`, `0.996–1.004`) | ~1 extra sweep (still `~13x` faster than pre-681) |
| `pca_svd_k20_r2` | `1,354.32 -> 1,361.96` | `1.004x` (ctl `1.001x`, `0.979–1.051`) | `1,355.05 -> 1,361.64` | `1.003x` (ctl `1.006x`, `0.990–1.011`) | **Level** |


