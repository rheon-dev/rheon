<!-- kind: landing -->
# rheon

Streaming online models with a Rust core. Highly optimized, bounded memory over unlimited data, rolling/decaying models

[GitHub](https://github.com/rheon-dev/rheon) · [Feature index](docs/FEATURES.md) · [End-to-end highlights](docs/HIGHLIGHTS.md) · [API reference](https://rheon-dev.github.io/rheon/)

```sh
pip install "rheon[polars,numpy]"
```

- **High throughput in bounded memory:** Rust engines fit online least squares at over 10 million rows per second across 20 factors from Parquet on an M4 MacBook Pro. Memory scales only with model state and active buffers, never with total rows processed.
- **Strictly out-of-sample on real clocks:** Every prediction uses only prior rows, and built-in embargoes prevent forward-looking targets from leaking future data. Native clocks handle timestamps, numeric counters like traded volume, gaps, and overnight session boundaries per group.
- **Sixty-six models across seven families in one pass:** Fit linear, robust, censored, GLM, and factorization-machine regressions, multiclass and ordinal classifiers, online trees, forests, rules, ensembles, dynamic factors, Markov-switching regimes, volatility, and spot realized covariance together across CPU cores. Run online model selection, coefficient-break tests, and regime detectors alongside them.
- **Polars streaming with on-the-fly windows and resume:** Chain [Polars](https://pola.rs) expressions and rheon's bounded EWMA operators (backward features and forward targets) from Parquet scan to disk output. Save and resume model state cleanly across static archives or live streams.

*Formerly `polars-online`:* starting in 2.0.0, the package is named `rheon` and its Polars interface lives in `rheon.polars`, with unchanged models, numerical results, and state files ([The 2.0 rename](docs/VERSIONS.md#the-20-rename)). Verified against scikit-learn, statsmodels, and river through tens of thousands of tests across over a dozen public datasets and synthetic streams.

| section | what it covers |
|---|---|
| [Introduction](#introduction) | [a first fit](#a-first-fit) · [the idea](#the-idea) · [terminology](#terminology) · [what you can rely on](#what-you-can-rely-on) · [install](#install) |
| [What you can do with it](#what-you-can-do-with-it) | four end-to-end workflows in [HIGHLIGHTS.md](docs/HIGHLIGHTS.md) and their demonstrated results |
| [Where to go next](#where-to-go-next) | [the feature index](docs/FEATURES.md) (one line and link per feature) · documentation map by reader journey |
| [Models](#models) | all seven model families with starting picks, linking each model in [MODELS.md](docs/MODELS.md) |
| [What this is not](#what-this-is-not) | scope boundaries: what rheon leaves to Polars and other tools |
| [Contributing and license](#contributing-and-license) | building from a git checkout and licensing |

## Introduction

Start with a complete working example, then review rheon's execution model, terminology, guarantees, and installation options.

### A first fit

In this example, you regress stock returns on two features across a simulated trading day. Because the true betas (coefficients on each feature) are known, you can check how accurately the model recovers them. To run it, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"` (see [Install](#install) for details).

Three concepts drive the code:

- A **spec** describes one model: its model family, input columns, and time-decay behavior.
- A **model bank** ([`ModelBank`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank)) fits one or more specs together in a single pass, maintaining an independent model for each spec and each group (here, each `stock_id`).
- `.rheon.fit_predict`, chained onto a Polars lazy query (a pipeline of steps that runs only when you ask for results), feeds rows through a model bank and appends each spec's outputs to the stream.

```python
from datetime import datetime

import numpy as np                              # used only to generate synthetic data
import polars as pl
from rheon import polars as rp

# 1. Generate a simulated trading day (09:30 to 16:00, 1 row/s cycling through stocks A, B, and C).
rng = np.random.default_rng(0)
n = 23_400                                      # 6.5 hours in seconds
signal_a = rng.standard_normal(n)               # independent standard-normal feature
signal_b = np.cumsum(rng.normal(0.0, 0.05, n))  # slowly drifting random-walk feature
prices = pl.DataFrame({
    "ts": pl.datetime_range(datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 16), "1s",
                            closed="left", eager=True),
    "stock_id": ["A", "B", "C"] * (n // 3),
    "signal_a": signal_a,
    "signal_b": signal_b,
    # True coefficients: signal_a ramps from 0.2 to 0.8; signal_b stays at -0.2.
    "ret": np.linspace(0.2, 0.8, n) * signal_a - 0.2 * signal_b + rng.standard_normal(n),
})
prices.write_parquet("prices.parquet")          # write to disk so every step scans it lazily

# 2. Fit an equally weighted ridge regression before 15:30 and save model state.
whole = rp.spec.ewridge(
    "whole",                                    # spec name (becomes the output column name)
    targets=["ret"], features=["signal_a", "signal_b"],
    half_life=float("inf"),                     # disable decay so every row has equal weight
    group="stock_id",                           # fit an independent model per stock
)
flat = (
    pl.scan_parquet("prices.parquet").head(21_600)   # scan rows before 15:30 lazily
    .rheon.fit_predict([whole], save_state="bank.state")   # stream through the bank and save state
    .rheon.unnest([whole])                     # expand output fields into regular columns
    .collect()                                  # execute the query
)
# 3. Inspect saved coefficients and serve the final 30 minutes without further learning.
saved = (
    rp.ModelBank.load("bank.state").coef()      # load saved coefficients (one row per term)
    .pivot("term", index="group", values="coef")   # reshape to one row per stock
)
served = (
    pl.scan_parquet("prices.parquet").tail(1_800)   # scan the final 30 minutes (15:30 to 16:00)
    .rheon.predict("bank.state")               # predict from saved state without learning
    .rheon.unnest([whole])
    .collect()
)

# 4. Fit a time-decayed local regression and record coefficients on every row.
local = rp.spec.ewridge(
    "local", targets=["ret"], features=["signal_a", "signal_b"], group="stock_id",
    clock="ts", half_life="10m",                # halve row weights every 10 minutes of ts
    gap_cap="5m",                               # cap single-step decay at 5 minutes
    coef_every=0,                               # emit current coefficients on every row
)
betas = pl.scan_parquet("prices.parquet").rheon.fit_predict([local]).rheon.unnest([local]).collect()   # one coefficient vector per input row

# 5. Predict a forward-looking target (mean return over the next 10 minutes) under an embargo.
fwd_ret = rp.ops.ewm_mean("ret", half_life=float("inf"), window_size="10m", reverse=True).alias("fwd_ret")
ahead = rp.spec.ewridge(
    "ahead", targets=[fwd_ret], features=["signal_a", "signal_b"], group="stock_id",
    clock="ts", half_life="10m", gap_cap="5m",
    embargo="10m",                              # hold each row 10 minutes before learning its target
)
ahead_out = pl.scan_parquet("prices.parquet").rheon.fit_predict([ahead]).rheon.unnest([ahead]).collect()   # out-of-sample predictions of fwd_ret
```

**Step 1 — Simulated input data (`prices`).** The script writes `prices` to a Parquet file so steps 2 through 5 read it lazily. Its first six rows:

| ts | stock_id | signal_a | signal_b | ret |
|---|---|---:|---:|---:|
| 09:30:00 | A | 0.13 | 0.01 | -0.10 |
| 09:30:01 | B | -0.13 | 0.03 | 0.60 |
| 09:30:02 | C | 0.64 | 0.02 | 0.39 |
| 09:30:03 | A | 0.10 | -0.03 | 0.21 |
| 09:30:04 | B | -0.54 | -0.08 | -0.08 |
| 09:30:05 | C | 0.36 | -0.01 | 0.24 |

**Step 2 — Equally weighted ridge before 15:30 (`flat`).** The `ewridge` spec computes ridge regression from running sums (compact statistics stored instead of raw rows). Setting `half_life=float("inf")` turns off decay so every row carries equal weight, matching a full regression over all rows learned so far. Calling `.rheon.fit_predict` adds one output column per spec (a Polars `Struct` named after the spec), and chaining `.rheon.unnest` expands its fields into regular columns. For stock A, `flat` starts with:

| ts | ret | pred_ret | resid_ret | weight_sum | withheld_reason |
|---|---:|---:|---:|---:|---|
| 09:30:00 | -0.10 | null | null | 0 | above_max_error_inflation |
| 09:30:03 | 0.21 | null | null | 1 | above_max_error_inflation |
| 09:30:06 | 0.52 | null | null | 2 | above_max_error_inflation |
| 09:30:09 | 1.22 | null | null | 3 | above_max_error_inflation |
| 09:30:12 | -1.18 | null | null | 4 | above_max_error_inflation |
| 09:30:15 | -1.02 | null | null | 5 | above_max_error_inflation |
| 09:30:18 | 0.13 | null | null | 6 | above_max_error_inflation |
| 09:30:21 | 0.36 | 0.36 | -0.00 | 7 | null |

Each row's `pred_ret` uses only prior rows of that stock, `resid_ret` is `ret` minus `pred_ret`, and `weight_sum` is the weight backing the prediction (here, prior rows learned). On each stock's first seven rows, rheon leaves `pred_ret` null and records `above_max_error_inflation` in `withheld_reason`. A fit of three coefficients from fewer than seven rows adds more error to a new row's prediction than the noise itself, so the default gate waits ([Warm-up gates](docs/MODELS.md#warm-up-gates)).

**Step 3 — Saved state (`saved`) and frozen serving (`served`).** At 15:30, the saved coefficients sit near the average true betas up to that point: `0.48` on `signal_a` (whose true beta ramps from `0.2` to `0.75` by 15:30) and `-0.2` on `signal_b`:

| group | intercept | signal_a | signal_b |
|---|---:|---:|---:|
| A | -0.01 | 0.48 | -0.19 |
| B | -0.01 | 0.45 | -0.19 |
| C | 0.01 | 0.48 | -0.20 |

Calling `.rheon.predict("bank.state")` predicts rows from 15:30 onward using that fixed state without learning from them, so `weight_sum` stays at 7,200 rows per stock. For stock A, `served` begins:

| ts | pred_ret | weight_sum |
|---|---:|---:|
| 15:30:00 | 0.24 | 7200 |
| 15:30:03 | 0.22 | 7200 |
| 15:30:06 | 0.72 | 7200 |

To keep learning from new rows instead of serving a frozen state, see [Resume from a saved state](docs/how-to/resume-from-a-saved-state.md).

**Step 4 — Local time-decayed fit (`betas`).** Adding a clock (timestamp column `ts`), `gap_cap="5m"` (required with any clock: gaps longer than five minutes decay as five minutes), and `half_life="10m"` halves each row's weight every ten minutes of elapsed time. Because this fit shifts over the day, saving only the final state does not summarize the whole session ([Local fits](docs/explanation/time-and-decay.md#local-fits)). Setting `coef_every=0` writes the current coefficients on every row (after learning that row, from the latest solve). Hourly from 10:30 onward, stock A's estimated beta on `signal_a` tracks the true ramp (`0.29`, `0.38`, `0.48`, `0.57`, `0.66`, and `0.75`):

| ts | coef_ret_signal_a | coef_ret_signal_b |
|---|---:|---:|
| 10:30:00 | 0.30 | -0.16 |
| 11:30:00 | 0.35 | -0.16 |
| 12:30:00 | 0.47 | -0.21 |
| 13:30:00 | 0.57 | -0.18 |
| 14:30:00 | 0.66 | -0.22 |
| 15:30:00 | 0.72 | -0.18 |

**Step 5 — Forward-looking target under an embargo (`ahead_out`).** `fwd_ret` is a Polars expression (a column computation like `pl.col("x") + 1`) built with `rp.ops.ewm_mean(..., reverse=True)`. It computes each stock's time-weighted mean return over the next ten minutes, so its value is unknown until ten minutes after each row. With `embargo="10m"`, the bank predicts each row immediately and waits ten minutes before learning from it. Consequently, `ahead` learns nothing between 09:30 and 09:40, and `resid_fwd_ret` stays null on every row because the target is unknown at prediction time. `.rheon.fit_predict` rejects any `embargo` shorter than the target's ten-minute lookahead ([Why every prediction is out-of-sample](docs/explanation/out-of-sample.md)). Under decay, `weight_sum` is now a decayed weight rather than a row count. Sampled every five minutes for stock A:

| ts | pred_fwd_ret | resid_fwd_ret | weight_sum |
|---|---:|---:|---:|
| 09:30:00 | null | null | 0 |
| 09:35:00 | null | null | 0 |
| 09:40:00 | null | null | 0 |
| 09:45:00 | -0.17 | null | 85 |
| 09:50:00 | -0.26 | null | 145 |

### The idea

Every rheon pipeline runs rows strictly forward through one execution loop:

```text
clock-ordered stream (Parquet / Arrow)
  |
  v
predict row t from state_{t-1}  -->  out-of-sample output  -->  sink_parquet
  |
  v  (hold until embargo / forward window clears)
update state_t with row t       -->  bounded memory; save & resume state
```

Keep five design principles in mind when building a pipeline:

**Every prediction and diagnostic is out-of-sample.** Predictions and diagnostics for row `t` depend strictly on rows learned before `t`, never on row `t` itself. See [DIAGNOSTICS.md](docs/DIAGNOSTICS.md) for what each diagnostic measures.

**Streams can be far larger than memory.** Open Parquet inputs with `pl.scan_parquet("ticks/*.parquet")`, chain `.rheon.fit_predict(...)`, and finish with `.sink_parquet("fitted.parquet")` instead of `.collect()`. Avoid Polars operations like `sort`, an early `collect()`, or grouped `rolling` before the bank, because they materialize the entire input in memory ([What streams, and what does not](docs/explanation/chunk-invariance-and-streaming.md#what-streams-and-what-does-not)).

**Row order matters whenever a model decays or uses a clock.** With decay enabled, older rows carry less weight, and any spec with a `clock` rejects rows that step backward in time. Write larger-than-memory datasets to disk in clock order ahead of time rather than sorting in memory. Without decay or a clock, closed-form and accumulation models give the same result in any row order ([Without a decay](docs/explanation/time-and-decay.md#without-a-decay), and [the models at a glance](docs/MODELS.md#the-models-at-a-glance) for each model's category).

**Features and targets can use streaming windows expressed in Polars.** Add backward-looking features (such as a 1-minute decayed mean of the mid-price) as columns in the query before the bank. Pass forward-looking targets (such as the next minute's VWAP minus the mid-price) directly into `targets` so the bank learns them once that minute elapses. Window operators always require rows in clock order ([Make features that look back over the stream](docs/how-to/make-window-features.md)).

**A model bank runs three ways with identical results.** Run it inside a Polars query with `.rheon.fit_predict`, drive it chunk by chunk in Python with `ModelBank.fit_predict`, or run the standalone `rheon` command-line program with no Python at all. Dedicated guides cover each mode: [in a query](docs/how-to/run-a-bank-in-a-query.md), [in a Python loop](docs/how-to/run-a-bank-in-a-python-loop.md), and [from the command line](docs/how-to/run-a-bank-from-the-command-line.md).

### Terminology

rheon uses a few terms in specific ways. The [glossary](docs/GLOSSARY.md) defines the full vocabulary used across the documentation:

| term | meaning |
|---|---|
| **spec** | the definition of one model: which model to fit, which columns it reads, and how it handles time (built by functions like `rp.spec.ewridge(...)`) |
| **model bank**, or **bank** | a collection of models (one per spec and per group) fitted together over the same rows, held by [`ModelBank`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank) |
| **stream** | the sequence of input rows in the order the bank reads them |
| **chunk** | one slice of the stream processed at a time: `chunk_size` rows in a Polars query (100,000 by default), or each frame passed to `ModelBank.fit_predict` |
| **state** | everything a model bank has learned (plus any buffered rows waiting on an embargo or window) |
| **clock**, **decay** | `clock=` names the column measuring distance between rows; decay halves each past row's weight every `half_life` units along that clock ([Time and decay](docs/explanation/time-and-decay.md)) |
| **`weight_sum`** | the total decayed weight behind a prediction, checked against `min_weight` ([`weight_sum`: the weight behind a prediction](docs/explanation/warm-up-and-readiness.md#weight_sum-the-weight-behind-a-prediction)) |

### What you can rely on

These guarantees apply to every spec, regardless of how you run the bank:

| | |
|---|---|
| **out-of-sample predictions** | Every row is predicted before its target is learned ([Why every prediction is out-of-sample](docs/explanation/out-of-sample.md)). Forward-looking targets are learned only after their lookahead window closes ([Make a target that looks ahead](docs/how-to/make-a-target-that-looks-ahead.md)). |
| **bounded memory** | Memory scales with model state plus any rows buffered for a delay or window, never with total rows processed ([Where the time and memory go](docs/explanation/where-the-time-and-memory-go.md)). |
| **any chunking** | Processing in 1 chunk or 1,000, even when saving and resuming mid-stream, produces bit-for-bit identical predictions. Only which rows carry periodic coefficient outputs (`coef`, `support_coef`, and companion standard errors) can shift ([Chunk invariance and streaming](docs/explanation/chunk-invariance-and-streaming.md)). |
| **any thread count** | Changing `threads=` (or `RHEON_MAX_THREADS` as a process-wide default) affects speed only, never numerical results. Threads parallelize across specs and groups: with 64 groups, 14 threads reach 7.3× single-thread throughput ([Use more cores](docs/how-to/use-more-cores.md)). |
| **unusable values** | In features, targets, or weights, NaN, ±inf, and magnitudes above `1e100` are treated as null, as are nonzero weights below `1e-100` ([the range of numbers](docs/DATA-QUALITY.md#the-range-of-numbers)). That keeps sentinels like `1e300` out of models; in-range sentinels like `-999` do reach models, and [`bank.check()`](docs/how-to/check-data-quality.md) flags recurring ones. A null target still emits a prediction and advances the clock without learning that target; a null feature or weight skips the row completely ([Hold a row back](docs/how-to/hold-a-row-back.md)). |
| **zero weights** | Rows with weight 0 receive a prediction, but the model learns nothing and the clock does not advance. The next row decays as if the zero-weight row were absent ([Weight rows](docs/how-to/weight-rows.md)). |
| **one `weight_sum`** | `weight_sum` means the same thing across every model, so a single `min_weight` threshold behaves consistently for every spec in a bank ([`weight_sum`: the weight behind a prediction](docs/explanation/warm-up-and-readiness.md#weight_sum-the-weight-behind-a-prediction)). |
| **a clock policy** | Specs with a clock cap each step at `gap_cap` and apply `session_gap` at session boundaries. Backward steps that the model would learn from raise an error naming the row, unless `restart_after_step_back` resets the model or `on_step_back="skip"` skips the late row with null outputs and no learning ([Handle sessions, gaps and steps back](docs/how-to/handle-sessions-gaps-and-steps-back.md)). |
| **named mistakes** | Keyword arguments are type-checked when you construct a spec. Missing columns raise an error upfront (naming the spec and the column's role) before any row is processed. |
| **tested** | 14,323 Rust tests and 35,638 Python cases (29,330 local and 6,308 oracle-grid cases, outside the 39 soak tests, counted on 2026-12-26 via `#[test]` under `crates/` and `uv run pytest --collect-only -q -m "not soak"`), checked against scikit-learn, statsmodels, river, and adversarial streams. CI runs on Linux and Windows on every push and weekly on macOS ([How the library is tested](docs/explanation/how-the-library-is-tested.md)). |
| **a stable API** | From 1.0 onward, minor releases add capabilities, fix incorrect numbers, and may introduce renamed aliases while old names keep working. Removals or semantic changes happen only in major releases, apart from a few documented minor-release default changes listed alongside the settings that restore earlier behavior ([Versions and the Polars pin](docs/VERSIONS.md#this-packages-own-versioning)). |

### Install

Install prebuilt wheels from PyPI with `pip` or `uv`:

```sh
pip install "rheon[polars]"      # or: uv add "rheon[polars]"
```

| need | detail |
|---|---|
| Python | 3.12 or newer; one wheel per platform covers all CPython 3.12+ versions ([How the library is tested](docs/explanation/how-the-library-is-tested.md) lists CI versions) |
| Polars | `polars>=1.37.0,<3`, installed by the `polars` extra. This is the range tested in CI rather than a strict guarantee; weekly CI and every release test against the newest Polars ([Versions and the Polars pin](docs/VERSIONS.md#the-polars-range)) |
| depends on | Only `polars` at runtime, and nothing at all for bare `import rheon` (which provides spec builders and Polars-free helpers). Wheels bundle Polars' Rust core directly, so no extra native libraries are needed |
| numpy | Optional; required only for `ModelBank.gram()`, `rheon.gram`, `rheon.corr`, `rp.sim`, and the collinearity and leakage checks in `bank.check()`. Install via `pip install "rheon[polars,numpy]"`. Without NumPy, those calls raise `ModuleNotFoundError`, and `bank.check()` reports a single `not_checked` finding covering those two checks |
| wheels | macOS (arm64, x86_64), Windows x64, and Linux (x64 glibc/musl, aarch64 glibc), published on PyPI and on each GitHub release alongside the command-line binaries. Other platforms build from the source distribution and require a stable Rust toolchain ([rustup](https://rustup.rs)) |
| x86-64 CPUs | Default x86-64 wheels require AVX2 and FMA, supported by most Intel and AMD CPUs since ~2013 (Intel Haswell, AMD Excavator and Zen), matching Polars' default wheels. Some budget Celeron, Pentium, and Atom chips lack them. On older CPUs or VMs that hide those instructions, importing `rheon` warns about the missing feature and running a model will crash with an illegal instruction; install `rheon-compat` instead. Apple Silicon and ARM Linux are unaffected (Python running under Rosetta on Apple Silicon is x86-64, and the warning notes this) |
| size | 40 to 48 MB to download and 110 to 154 MB installed, by platform |

**On an x86-64 CPU without AVX2, install `rheon-compat` instead of `rheon`.** It comes from the same source and version, compiled for baseline x86-64 CPUs, and still imports as `rheon` so your code stays identical. Because both packages provide the `rheon` module, install only one at a time (`pip uninstall rheon`, then `pip install "rheon-compat[polars]"`). Several models run faster with AVX2, so prefer `rheon` wherever your CPU supports it ([What the x86-64 wheels need](docs/VERSIONS.md#what-the-x86-64-wheels-need)). `rheon-compat` ships ARM wheels identical to `rheon`'s. If your deployment already guarantees CPU compatibility and you want to skip the import-time check, set `RHEON_SKIP_CPU_CHECK=1`.

To build from a git checkout, install `uv` and a stable Rust toolchain ([CONTRIBUTING.md](CONTRIBUTING.md)), then run from the repository root:

```sh
uv sync
uv run maturin develop --release -m crates/rheon-py/Cargo.toml
```

The examples across the how-to, explanation, and reference guides use synthetic frames built by the script on [Example data](docs/EXAMPLE-DATA.md).

**You can run the same model bank directly from Rust without Python** via the `rheon-bank` crate in this repository. It takes input columns as plain Rust slices, returns output fields as plain vectors, and matches the Python package bit for bit because both execute the same engine. Specs load from JSON produced by `rheon.spec.to_json(specs)` or Python's `json.dumps` on a spec dictionary. Saved state files are byte-for-byte compatible with `ModelBank.save` and `ModelBank.load`. Because the crate is not published on crates.io, add it to `Cargo.toml` as a git dependency pinned to a release tag. Run `cargo doc -p rheon-bank --open` in a checkout to view its API and see which interfaces depend on the Polars version.

## What you can do with it

**[HIGHLIGHTS.md](docs/HIGHLIGHTS.md) runs four end-to-end streaming workflows on planted ground truth**, showing what rheon delivers in a single bounded-memory pass at hundreds of thousands to millions of rows per second:

| workflow | demonstrated result |
|---|---|
| [Automate a round of model selection](docs/HIGHLIGHTS.md#automate-a-round-of-model-selection) | Fits 20 grid points across 2 targets on both time and volume clocks in one pass over multi-day Parquet files. Switches online selection on the day a new factor turns on, catches the factor jump in under 2 minutes (`09:31:57`), flags a 3× volatility shift in 7 seconds (`12:00:07`), and scores every slot lazily from disk. |
| [Build a forward-looking signal and resume it](docs/HIGHLIGHTS.md#build-a-forward-looking-signal-and-resume-it) | Computes forward and backward 5-minute [bounded EWMAs](docs/GLOSSARY.md#fitting-a-model) on the fly, feeds a stage-1 ridge residual into an embargoed stage-2 `huber` vs. `ewridge` comparison, and resumes mid-stream in a fresh Python process bit-for-bit in predictions and byte-for-byte in state. `huber` stays within `0.023` RMS of the true `0.5` coefficient through ±50 jumps (vs. `0.079` for `ewridge`). |
| [Prediction intervals on late-arriving residuals](docs/HIGHLIGHTS.md#prediction-intervals-on-late-arriving-residuals) | Holds ~90% coverage (`0.904`) under 25–35 s target delays at nearly half the width of a fixed-step interval (`1.56` vs. `2.99`), catches a planted slope flip with zero false alarms, and detects feature correlation switches in the same pass. |
| [Measure correlations on tick data](docs/HIGHLIGHTS.md#measure-correlations-on-tick-data) | Aligns three asynchronous tick streams lazily on refresh times with `rp.stream.refresh_time` and `ew_cov`, recovering `0.32`–`0.36` of a planted `0.5` correlation where a fixed `0.1`-unit grid collapses to `0.01`–`0.02`. |

**[The capabilities index](docs/HIGHLIGHTS.md#capabilities)** maps all 16 capabilities exercised across those workflows directly to their code steps and full guides. Together they cover bounded EWMAs, `embargo`, two-stage regressions, multi-spec grids, break and regime detectors, online selection, streaming evaluation, delay-aware conformal intervals, refresh-time alignment, and exact state resume.

## Where to go next

Start with **[the feature index](docs/FEATURES.md)** for a one-line summary and link covering every model, function, method, shared spec parameter, error, warning, environment variable, and command-line option. Keep [CHEATSHEET.md](docs/CHEATSHEET.md) open for eighteen copy-paste streaming patterns, and use [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) to diagnose errors or null predictions. Switching from scikit-learn, statsmodels, arch, river, or Polars rolling expressions? Start with [Coming from other libraries](docs/explanation/coming-from-other-libraries.md). To explore by topic, pick the reader journey that matches your goal.

### Running, saving, and scaling

Run a model bank over Parquet files or live streams, save and resume state, tune throughput, and manage upgrades.

| goal | tutorials & how-tos | reference & explanation |
|---|---|---|
| Run a bank in Python or command line | [Stream from Parquet (tutorial)](docs/tutorials/stream-from-parquet.md) · [in a query](docs/how-to/run-a-bank-in-a-query.md) · [in a Python loop](docs/how-to/run-a-bank-in-a-python-loop.md) · [from the command line](docs/how-to/run-a-bank-from-the-command-line.md) | [RUNNER.md](docs/RUNNER.md) · [Chunk invariance and streaming](docs/explanation/chunk-invariance-and-streaming.md) · [Polars interfaces](docs/explanation/polars-interfaces.md) |
| Connect external engines | [hand the output to Arrow](docs/how-to/hand-the-output-to-arrow.md) · [feed from a database](docs/how-to/feed-a-bank-from-a-database.md) · [run in Pathway](docs/how-to/run-a-bank-in-pathway.md) | [Polars interfaces](docs/explanation/polars-interfaces.md) |
| Save, resume, and serve state | [Fit, save, and serve (tutorial)](docs/tutorials/fit-save-and-serve.md) · [save a state](docs/how-to/save-a-state.md) · [resume from a state](docs/how-to/resume-from-a-saved-state.md) · [resume a window run](docs/how-to/resume-a-window-run.md) · [serve from a state](docs/how-to/serve-from-a-saved-state.md) · [read without rheon](docs/how-to/read-a-state-without-this-library.md) | [STATE-WORKFLOW.md](docs/STATE-WORKFLOW.md) · [State and resuming](docs/explanation/state-and-resuming.md) |
| Speed, memory, and versions | [set chunk size](docs/how-to/set-the-chunk-size.md) · [use more cores](docs/how-to/use-more-cores.md) · [bound memory](docs/how-to/bound-memory.md) · [fit hundreds of features](docs/how-to/fit-hundreds-of-features.md) · [reproduce an earlier version](docs/how-to/reproduce-an-earlier-versions-fit.md) | [PERFORMANCE.md](docs/PERFORMANCE.md) · [Where time and memory go](docs/explanation/where-the-time-and-memory-go.md) · [VERSIONS.md](docs/VERSIONS.md) · [How rheon is tested](docs/explanation/how-the-library-is-tested.md) |

### Models, clocks, and streaming features

Choose a model, configure time decay and session policies, and compute streaming window features or forward targets.

| goal | tutorials & how-tos | reference & explanation |
|---|---|---|
| Choose and configure a model | [A first fit (tutorial)](#a-first-fit) · [choose a model](docs/how-to/choose-a-model.md) · [one model per group](docs/how-to/fit-one-model-per-group.md) · [weight rows](docs/how-to/weight-rows.md) · [hold a row back](docs/how-to/hold-a-row-back.md) · [targets missing on different rows](docs/how-to/fit-targets-that-go-missing-on-different-rows.md) · [generalized linear models](docs/how-to/fit-a-generalized-linear-model.md) · [hazard models](docs/how-to/fit-a-hazard-model.md) · [count targets](docs/how-to/fit-a-count-target.md) · [bound coefficients](docs/how-to/bound-the-coefficients.md) | [MODELS.md](docs/MODELS.md) ([at a glance](docs/MODELS.md#the-models-at-a-glance), [shared parameters](docs/MODELS.md#what-every-spec-takes)) · [OUTPUTS.md](docs/OUTPUTS.md) · [Out-of-sample predictions](docs/explanation/out-of-sample.md) · [Coming from other libraries](docs/explanation/coming-from-other-libraries.md) · [Against scikit-learn](docs/explanation/against-scikit-learn.md) |
| Clocks, decay, and embargoes | [Local fit with a clock (tutorial)](docs/tutorials/local-fit-with-a-clock.md) · [sessions, gaps, and steps back](docs/how-to/handle-sessions-gaps-and-steps-back.md) · [put rows in clock order](docs/how-to/put-rows-in-clock-order.md) · [forget rows past a window](docs/how-to/forget-rows-past-a-window.md) · [fit locally along a feature](docs/how-to/fit-locally-along-a-feature.md) · [learn targets known late](docs/how-to/learn-targets-known-late.md) · [follow a moving level](docs/how-to/follow-a-level-that-moves.md) | [The clock and its units](docs/MODELS.md#the-clock-and-its-units) · [Time and decay](docs/explanation/time-and-decay.md) |
| Streaming windows and features | [Multi-asset panel pipeline (tutorial)](docs/tutorials/multi-asset-panel-pipeline.md) · [backward window features](docs/how-to/make-window-features.md) · [invert a window formula](docs/how-to/invert-a-window-formula.md) · [forward-looking targets](docs/how-to/make-a-target-that-looks-ahead.md) · [scale by spread](docs/how-to/scale-a-feature-by-its-spread.md) · [weight by robust scale](docs/how-to/weight-rows-by-a-robust-scale.md) · [align asynchronous ticks](docs/how-to/align-series-that-tick-at-their-own-times.md) · [fit on factor residuals](docs/how-to/fit-on-factor-residuals.md) | [WINDOWS.md](docs/WINDOWS.md) |

### Outputs, Grams, and unsupervised structure

Read model outputs, pool sufficient Grams across blocks, and track moments, correlations, clusters, and regimes.

| goal | how-tos | reference & explanation |
|---|---|---|
| Inspect outputs and groups | [inspect a bank](docs/how-to/inspect-a-bank.md) · [find an output field](docs/how-to/find-an-output-field.md) · [read coefficients](docs/how-to/read-the-coefficients.md) · [close groups](docs/how-to/close-groups.md) | [OUTPUTS.md](docs/OUTPUTS.md) · [Grids, instances, and slots](docs/explanation/grids-and-instances.md) |
| Fit from saved Grams | [weekly Grams and pooling](docs/how-to/fit-weekly-grams-in-one-pass.md) · [ridge, collinearity, and Huber on a Gram](docs/how-to/fit-a-ridge-from-a-gram.md) · [stable and per-block columns](docs/how-to/select-columns-stably-over-weeks.md) · [read and compact saved Grams](docs/how-to/read-grams-from-saved-files.md) | [GRAM.md](docs/GRAM.md) |
| Moments, correlations, and PCA | [flag joint outliers](docs/how-to/flag-joint-outliers.md) · [track higher-order moments](docs/how-to/track-exponentially-weighted-moments.md) · [principal components](docs/how-to/track-principal-components.md) · [find which series leads](docs/how-to/find-which-series-leads.md) · [screen features](docs/how-to/screen-features-against-a-target.md) · [average correlation](docs/how-to/track-the-average-correlation.md) · [block covariance from ticks](docs/how-to/estimate-a-blocks-covariance-from-ticks.md) · [repair a correlation matrix](docs/how-to/repair-and-score-a-correlation-matrix.md) | [MODELS.md](docs/MODELS.md) · [Asynchronous series](docs/explanation/asynchronous-series.md) |
| Clusters, regimes, and anomalies | [keep `kmeans` centers on data](docs/how-to/keep-kmeans-centers-on-the-data.md) · [choose `micro`'s `eps`](docs/how-to/keep-kmeans-centers-on-the-data.md#choose-micros-eps) · [choose covariance type](docs/how-to/choose-a-covariance-type.md) · [keep `hmm` states on regimes](docs/how-to/keep-hmm-states-on-their-regimes.md) · [read a sequential test](docs/how-to/read-a-sequential-test.md) · [detect streaming anomalies](docs/how-to/detect-streaming-anomalies.md) | [REGIMES.md](docs/REGIMES.md) · [Bandits and anomalies](docs/models/bandits-anomalies.md) |

### Diagnostics, quality, and tuning

Verify input quality, monitor model diagnostics and prediction intervals, and select model settings online or by grid search.

| goal | tutorials & how-tos | reference & explanation |
|---|---|---|
| Data quality and readiness | [check data quality](docs/how-to/check-data-quality.md) · [decide when a model is ready](docs/how-to/decide-when-a-model-is-ready.md) · [check feature health](docs/how-to/check-feature-health.md) · [find an influential row](docs/how-to/find-an-influential-row.md) · [check the scale](docs/how-to/check-the-scale.md) | [DATA-QUALITY.md](docs/DATA-QUALITY.md) · [Warm-up and readiness](docs/explanation/warm-up-and-readiness.md) · [How data quality checks work](docs/explanation/how-data-quality-checks-work.md) |
| Diagnostics, intervals, and scoring | [Monitor and diagnose a stream (tutorial)](docs/tutorials/monitor-and-diagnose-a-stream.md) · [detect a break](docs/how-to/detect-a-break.md) · [check standard errors](docs/how-to/check-standard-errors.md) · [find what a model misses](docs/how-to/find-what-the-model-misses.md) · [measure heavy tails](docs/how-to/measure-heavy-tails.md) · [compare two models](docs/how-to/compare-two-models.md) · [evaluate an output frame](docs/how-to/evaluate-an-output-frame.md) · [prediction intervals](docs/how-to/put-an-interval-on-a-prediction.md) · [check a two-stage fit](docs/how-to/check-a-two-stage-fit.md) · [test a detector on known truth](docs/how-to/test-a-detector-on-known-truth.md) | [DIAGNOSTICS.md](docs/DIAGNOSTICS.md) · [How diagnostics work](docs/explanation/how-diagnostics-work.md) |
| Tune grids and regularization | [tune with `grid_search`](docs/CALIBRATION.md) · [ridge and half-life](docs/how-to/choose-a-ridge-and-half-life.md) · [choose among a grid online](docs/how-to/choose-among-a-grid-online.md) · [choose settings by hand](docs/how-to/choose-among-a-grid-online.md#choose-on-one-half-and-report-on-the-other) · [columns on the lasso path](docs/how-to/choose-columns-on-the-lasso-path.md) · [when `ewridge` solves](docs/how-to/choose-when-ewridge-solves.md) · [start from a prior fit](docs/how-to/start-from-a-prior-fit.md) · [blend sessions with the long run](docs/how-to/blend-each-session-with-the-long-run.md) | [VALIDATION.md](docs/VALIDATION.md) · [Grids, instances, and slots](docs/explanation/grids-and-instances.md) |
| Tune model-specific parameters | [Kalman drift speed](docs/how-to/choose-a-kalman-drift-speed.md) · [learning rate](docs/how-to/choose-a-learning-rate.md) · [`ftrl`'s penalties](docs/how-to/choose-ftrl-penalties.md) · [Holt's smoothing](docs/how-to/choose-holts-smoothing.md) · [changepoint hazard](docs/how-to/choose-a-changepoint-hazard.md) | [The robust scale](docs/explanation/robust-scale.md) |

Additional resources: [CHEATSHEET.md](docs/CHEATSHEET.md), [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), the generated API reference at <https://rheon-dev.github.io/rheon/>, the complete document directory in [docs/README.md](docs/README.md), release notes in [CHANGELOG.md](CHANGELOG.md), the glossary in [GLOSSARY.md](docs/GLOSSARY.md), and [llms.txt](llms.txt) for coding agents ([llmstxt.org](https://llmstxt.org)).

## Models

rheon includes sixty-six models organized into seven families, each answering a different kind of question about a stream. Shared parameters (clock, grouping, and warm-up gates) behave identically across every model ([What every spec takes](docs/MODELS.md#what-every-spec-takes)). For a detailed decision guide, see [Choose a model](docs/how-to/choose-a-model.md):

| family | question & starting point | models |
|---|---|---|
| [Regression models](docs/models/regression.md) | What will the target be? **Start here:** `ewridge` (or `huber` for outliers) | `ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `expectile`, `sgd`, `pa`, `ftrl`, `fm`, `glm`, `tobit`, `isotonic` |
| [Forecasting, kernels, and trees](docs/models/forecasting-and-trees.md) | How does a series evolve from its past, curves, or splits? **Start here:** `ar` or `holt` | `holt`, `ar`, `sarima`, `vector_ar`, `krls`, `knn_regressor`, `hoeffding_tree_regressor`, `amf_regressor`, `hat_regressor`, `sgt_regressor`, `amrules`, `arf_regressor`, `online_bagging_regressor`, `dynamic_factor` |
| [Covariance, moments, and dependence](docs/models/covariance-and-moments.md) | How do these columns vary, co-move, or depend on each other? **Start here:** `ew_cov` | `ew_cov`, `pca`, `ewm_moments`, `marginal`, `deco`, `rcov`, `audit`, `spectral`, `dependence` |
| [Volatility, distributions, and sketches](docs/models/volatility-and-distributions.md) | How volatile is the stream, and where do its tails sit? **Start here:** `garch` or `tdigest` | `garch`, `dcc`, `realized`, `power_variation`, `dist_fit`, `tdigest`, `ddsketch` |
| [Clustering and classification](docs/models/clustering.md) | Which cluster or class does this row belong to? **Start here:** `ew_class` or `kmeans` | `kmeans`, `gmm`, `micro`, `ew_class`, `hoeffding_tree_classifier`, `amf_classifier`, `hat_classifier`, `sgt_classifier`, `arf_classifier`, `online_bagging_classifier`, `online_boosting_classifier`, `knn_classifier`, `multinomial`, `ordinal` |
| [Sequential tests and regimes](docs/models/regimes.md) | Has something held or changed, and which regime is active? **Start here:** `bocpd` or `seqtest` | `seqtest`, `corrchange`, `bocpd`, `hmm`, `hawkes` |
| [Bandits and anomaly detection](docs/models/bandits-anomalies.md) | Which action should this row take, or is it anomalous? **Start here:** `random_cut_forest` | `bandit`, `half_space_trees`, `random_cut_forest` |

## What this is not

**rheon focuses on fitting models to rows that are already read and sorted in clock order.** Ingestion, joins, and sorting belong to Polars or an external streaming framework. A model bank can pull data from a database through Polars or run inside a stream processor. Because of [chunk invariance](docs/explanation/chunk-invariance-and-streaming.md), the chunk boundaries handed over by another engine never change the numerical outputs.

**When a spec uses a `clock`, sort rows by that column before passing them to the bank.** rheon does not buffer or reorder late-arriving rows. By default, a backward clock step raises an error naming the row. Two parameters override that behavior: `restart_after_step_back` resets the model when the backward jump exceeds a threshold, and `on_step_back="skip"` drops late rows (emitting null outputs, learning nothing, and incrementing `clock_backwards` in `ModelBank.summary()`). Skipped rows are discarded rather than reordered, so their targets are never learned. When resuming on input that overlaps rows already in a saved state, use `ModelBank.skip_learned` to drop the already-processed prefix ([Resume from a saved state](docs/how-to/resume-from-a-saved-state.md)). For targets whose values arrive after a delay, use [`embargo`](docs/how-to/learn-targets-known-late.md). Note that `clock`, `gap_cap`, `restart_after_step_back`, and `session` all describe time *within* an already-ordered stream, and none of them waits for out-of-clock rows.

rheon does provide five stream-preparation helpers in `rp.stream`:

- `rp.stream.merge` merges multiple clock-ordered streams (such as separate quote and trade files) into a single ordered stream without dropping rows.
- `rp.stream.refresh_time` aligns asynchronous series onto a shared refresh grid ([Align series that tick at their own times](docs/how-to/align-series-that-tick-at-their-own-times.md)).
- `rp.stream.bars` aggregates rows into tick, volume, dollar, or imbalance bars that close whenever a count or sum hits a threshold.
- `rp.stream.with_windows` evaluates `rp.ops` window operators over the clock ([Make features that look back over the stream](docs/how-to/make-window-features.md)). Available operators include exponentially weighted means, variances, quantiles, and moments, plus rolling extrema, quantiles, and ranks, cross-sectional group means and ranks, seasonal profiles, STL decompositions, and clock steps and lags.
- `rp.stream.embargo` duplicates a stream's timeline so each row's target is learned after a fixed delay ([Learn targets known late](docs/how-to/learn-targets-known-late.md)).

Everything outside that core scope is intentionally left to Polars or other specialized tools:

| not provided | use instead |
|---|---|
| data connectors and ingestion | a Polars reader before the bank, such as `pl.scan_parquet`, or `pl.scan_arrow_c_stream` for databases ([Feed a bank from a database](docs/how-to/feed-a-bank-from-a-database.md)) |
| calendar-bucketed aggregations, custom rolling UDFs, and as-of or interval joins | Polars' `group_by_dynamic`, `rolling`, `join_asof`, or `join_where` before the bank, or a streaming engine such as [Pathway](https://pathway.com) |
| watermarks or late-arrival reordering (`on_step_back="skip"` only drops late rows) | sort rows into clock order before the bank using Polars' `sort` or your stream processor |
| distributed cluster execution | single-process multithreading across specs and groups ([Use more cores](docs/how-to/use-more-cores.md)) |

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for local build instructions, test commands, and contribution guidelines. Contributor guides cover adding a new model ([EXTENDING.md](docs/EXTENDING.md)), what the test suite verifies ([TESTING.md](docs/TESTING.md)), cutting a release ([cut-a-release.md](docs/contributing/cut-a-release.md)), and the documentation style rules ([WRITING.md](docs/WRITING.md)).

rheon is licensed under Apache-2.0. To report a security vulnerability, see [SECURITY.md](SECURITY.md).
