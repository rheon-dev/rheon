<!-- kind: landing -->
# rheon

> **GitHub project:** [github.com/rheon-dev/rheon](https://github.com/rheon-dev/rheon)
>
> **Formerly polars-online:** starting in 2.0.0, the package is named `rheon` and its Polars interface lives in `rheon.polars`. All models, numerical results, and saved state files are unchanged. See [The 2.0 rename](docs/VERSIONS.md#the-20-rename) for the exact 1.x-to-2.0 name mapping.
>
> **Full feature index (one line per feature):** [FEATURES.md](docs/FEATURES.md) · **Four end-to-end workflows (model selection, stability, factor construction, asynchronous tick streams):** [HIGHLIGHTS.md](docs/HIGHLIGHTS.md)

rheon fits statistical and machine learning models online, one row at a time, using bounded memory over arbitrarily large datasets. Its core is written in Rust: online least squares processes over 10 million rows per second across 20 factors from a Parquet file on an M4 MacBook Pro. The library ships forty-seven models, verified against established libraries through tens of thousands of tests and parameter-by-parameter comparisons across more than a dozen public datasets and extensive synthetic data.

While fast on any tabular data, rheon is built specifically for ordered streams where sharding does not help, and its throughput over Parquet files is hard to match. Most models support exponentially decayed local fits that adapt to recent data along any increasing clock (row counts, timestamps, or numeric counters such as cumulative volume). Real-world clock issues like overnight session breaks, large gaps, and independent clocks per group are handled natively. Every prediction uses only past rows, so diagnostics stay strictly out-of-sample, and built-in embargoes prevent forward-looking targets from leaking future data into earlier estimates.

You can fit many different models, or a full grid of settings for one model, in a single pass over the data, parallelized across CPU cores. That makes large model-selection grids dramatically faster than fitting each option separately. Online regime detection is supported both through dedicated regime models and by exposing time-varying weights and diagnostics from rolling fits. Model state can be saved and resumed cleanly, letting you pause a run and keep learning as new data arrives.

Tight integration with [Polars](https://pola.rs) lets you define lagged features with standard Polars expressions or use rheon's own streaming window operators. Those include bounded EWMAs, which drop observations older than a hard time window so ancient rows do not linger forever, and forward-looking targets such as a reverse EWMA over upcoming rows. Forward targets are generated on the fly in the same pass, so you do not need to precompute or materialize target columns first. Meanwhile, the embargo keeps future information out of every prediction and diagnostic. The entire workflow can be saved and resumed on both static Parquet archives and live streams.

| section | what it covers |
|---|---|
| [Introduction](#introduction) | [a first fit](#a-first-fit) · [the idea](#the-idea) · [terminology](#terminology) · [what you can rely on](#what-you-can-rely-on) · [install](#install) |
| [What you can do with it](#what-you-can-do-with-it) | four end-to-end examples in [HIGHLIGHTS.md](docs/HIGHLIGHTS.md) and the capabilities they demonstrate |
| [Where to go next](#where-to-go-next) | [the feature index](docs/FEATURES.md) (one line and link per feature) · documentation map by task and kind |
| [Models](#models) | all five model families, linking each model's entry in [MODELS.md](docs/MODELS.md) |
| [What this is not](#what-this-is-not) | scope boundaries: what rheon leaves to Polars and other tools |
| [Contributing and license](#contributing-and-license) | building from a git checkout and licensing |

## Introduction

Start with a complete working example, then review rheon's core concepts, terminology, guarantees, and installation options.

### A first fit

In this example, you regress stock returns on two features across a simulated trading day. Because the true betas (coefficients on each feature) are known, you can check how accurately the model recovers them. To run it, install rheon with Polars and NumPy via `pip install "rheon[polars,numpy]"` (see [Install](#install) for details).

Three concepts drive the code:

- A **spec** describes one model: its model family, input columns, and time-decay behavior.
- A **model bank** ([`ModelBank`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank)) fits one or more specs together in a single pass, maintaining an independent model for each spec and each group (here, each `stock_id`).
- `.rheon.fit_predict`, chained onto a Polars lazy query (a pipeline of steps that runs only when you ask for results), feeds rows through a model bank and appends each spec's outputs to the stream.

```python
from datetime import datetime

import numpy as np                              # only to make up the rows
import polars as pl
from rheon import polars as rp

# 1. Make up the input: a trading day, 9:30 to 16:00, a row a second for stocks A, B and C in turn.
rng = np.random.default_rng(0)
n = 23_400                                      # six and a half hours of seconds
signal_a = rng.standard_normal(n)               # new every second
signal_b = np.cumsum(rng.normal(0.0, 0.05, n))  # wanders slowly
prices = pl.DataFrame({
    "ts": pl.datetime_range(datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 16), "1s",
                            closed="left", eager=True),
    "stock_id": ["A", "B", "C"] * (n // 3),
    "signal_a": signal_a,
    "signal_b": signal_b,
    # beta 0.2 rising to 0.8 on signal_a, and -0.2 on signal_b
    "ret": np.linspace(0.2, 0.8, n) * signal_a - 0.2 * signal_b + rng.standard_normal(n),
})
prices.write_parquet("prices.parquet")          # on disk: every fit in this block reads it back as a query

# 2. A fit with every row weighted the same: fit the rows before 15:30, and save the state.
whole = rp.spec.ewridge(
    "whole",                                    # the spec's name: it names the output column
    targets=["ret"], features=["signal_a", "signal_b"],
    half_life=float("inf"),                     # no forgetting: every row counts the same
    group="stock_id",                           # one regression per stock
)
flat = (
    pl.scan_parquet("prices.parquet").head(21_600)   # a query over the file's rows before 15:30
    .rheon.fit_predict([whole], save_state="bank.state")   # adds a column "whole", saves the state
    .rheon.unnest([whole])                     # as columns: pred_<target>, resid_<target>, ...
    .collect()                                  # runs the query
)
# 3. Read the fit back from the saved state, and serve the last half hour from it.
saved = (
    rp.ModelBank.load("bank.state").coef()      # the fit in the file, a row per coefficient
    .pivot("term", index="group", values="coef")   # a row per stock, a column per term
)
served = (
    pl.scan_parquet("prices.parquet").tail(1_800)   # the last half hour, from 15:30
    .rheon.predict("bank.state")               # predicts each row from the state, learns nothing
    .rheon.unnest([whole])
    .collect()
)

# 4. A fit that follows the recent rows, and its betas on every row.
local = rp.spec.ewridge(
    "local", targets=["ret"], features=["signal_a", "signal_b"], group="stock_id",
    clock="ts", half_life="10m",                # a row's weight halves every ten minutes of ts
    gap_cap="5m",                               # and a gap longer than five minutes decays as five
    coef_every=0,                               # the coefficients on every row
)
betas = pl.scan_parquet("prices.parquet").rheon.fit_predict([local]).rheon.unnest([local]).collect()   # a row of betas per input row

# 5. A target that looks ahead: each row's mean return over the next ten minutes.
fwd_ret = rp.ops.ewm_mean("ret", half_life=float("inf"), window_size="10m", reverse=True).alias("fwd_ret")
ahead = rp.spec.ewridge(
    "ahead", targets=[fwd_ret], features=["signal_a", "signal_b"], group="stock_id",
    clock="ts", half_life="10m", gap_cap="5m",
    embargo="10m",                              # learn each row once its ten minutes have passed
)
ahead_out = pl.scan_parquet("prices.parquet").rheon.fit_predict([ahead]).rheon.unnest([ahead]).collect()   # each row's prediction of fwd_ret
```

**Step 1 generates synthetic input data** (`prices`) and writes it to a Parquet file so every later step reads it lazily. The first six rows look like this:

| ts | stock_id | signal_a | signal_b | ret |
|---|---|---:|---:|---:|
| 09:30:00 | A | 0.13 | 0.01 | -0.10 |
| 09:30:01 | B | -0.13 | 0.03 | 0.60 |
| 09:30:02 | C | 0.64 | 0.02 | 0.39 |
| 09:30:03 | A | 0.10 | -0.03 | 0.21 |
| 09:30:04 | B | -0.54 | -0.08 | -0.08 |
| 09:30:05 | C | 0.36 | -0.01 | 0.24 |

**Step 2 fits an equally weighted ridge regression on rows before 15:30 and saves the learned state.** The `ewridge` spec computes ridge regression from running sums (compact statistics stored instead of raw rows). Setting `half_life=float("inf")` turns off decay so every row carries equal weight. At any point in the stream, the fit matches a full regression over all rows learned so far, which makes the saved state a faithful summary for serving future data. Calling `.rheon.fit_predict` adds one output column per spec (a Polars `Struct` named after the spec), and chaining `.rheon.unnest` expands its fields into regular columns. For stock A, `flat` starts with:

| ts | ret | pred_ret | resid_ret | weight_sum | withheld_reason |
|---|---:|---:|---:|---:|---|
| 09:30:00 | -0.10 | null | null | 0 | above_max_error_inflation |
| 09:30:03 | 0.21 | null | null | 1 | above_max_error_inflation |
| 09:30:06 | 0.52 | null | null | 2 | above_max_error_inflation |
| 09:30:09 | 1.22 | -0.47 | 1.69 | 3 | null |
| 09:30:12 | -1.18 | 1.64 | -2.81 | 4 | null |

Each row's `pred_ret` comes strictly from earlier rows of that stock, and `resid_ret` is `ret` minus `pred_ret`. `weight_sum` shows how much weight backed that prediction (here, the count of prior rows learned for that stock). The first three rows for each stock do not have enough observations yet, so rheon leaves `pred_ret` null and records why in `withheld_reason` ([Warm-up gates](docs/MODELS.md#warm-up-gates)).

**Step 3 inspects the saved state and serves predictions for the final half hour.** The coefficients saved at 15:30 sit right around the average true betas up to that time: `0.48` on `signal_a` (whose true beta ramps from `0.2` to `0.75` by 15:30) and `-0.2` on `signal_b`. Here is `saved`:

| group | intercept | signal_a | signal_b |
|---|---:|---:|---:|
| A | -0.01 | 0.48 | -0.19 |
| B | -0.01 | 0.45 | -0.19 |
| C | 0.01 | 0.48 | -0.20 |

Calling `.rheon.predict("bank.state")` predicts the rows from 15:30 onward using that fixed state without learning from them. Because nothing new is learned, `weight_sum` stays at 7,200 rows per stock. For stock A, `served` begins:

| ts | pred_ret | weight_sum |
|---|---:|---:|
| 15:30:00 | 0.24 | 7200 |
| 15:30:03 | 0.22 | 7200 |
| 15:30:06 | 0.72 | 7200 |

To keep learning from new rows instead of serving a frozen state, see [Resume from a saved state](docs/how-to/resume-from-a-saved-state.md).

**Step 4 switches to a local fit that tracks recent data.** Give the spec a clock (timestamp column `ts`), `gap_cap="5m"` (required whenever you set a clock: gaps longer than five minutes decay as five minutes), and `half_life="10m"`. Now each row's weight halves every ten minutes of elapsed time. Because this fit is local and shifts over the day, saving only the final state does not summarize the whole session ([Local fits](docs/explanation/time-and-decay.md#local-fits)). Setting `coef_every=0` outputs the model's current betas on every row (after learning that row, from the latest solve). Hourly from 10:30 onward, stock A's estimated beta on `signal_a` tracks the true values (`0.29`, `0.38`, `0.48`, `0.57`, `0.66`, and `0.75`):

| ts | coef_ret_signal_a | coef_ret_signal_b |
|---|---:|---:|
| 10:30:00 | 0.30 | -0.16 |
| 11:30:00 | 0.35 | -0.16 |
| 12:30:00 | 0.47 | -0.21 |
| 13:30:00 | 0.57 | -0.18 |
| 14:30:00 | 0.66 | -0.22 |
| 15:30:00 | 0.72 | -0.18 |

**Step 5 predicts a forward-looking target.** `fwd_ret` is a Polars expression (a column computation like `pl.col("x") + 1`) built with `rp.ops.ewm_mean(..., reverse=True)`. It computes each stock's time-weighted mean return over the next ten minutes, so its value at any row is not known until ten minutes after that row. With `embargo="10m"`, the bank predicts each row immediately and waits ten minutes before learning from it. That means `ahead` learns nothing between 09:30 and 09:40, and `resid_fwd_ret` stays null on every row because the target is not yet known at prediction time. `.rheon.fit_predict` rejects any `embargo` shorter than the target's ten-minute lookahead ([Why every prediction is out-of-sample](docs/explanation/out-of-sample.md)). Under decay, `weight_sum` is now a decayed weight rather than a raw row count. Sampled every five minutes for stock A:

| ts | pred_fwd_ret | resid_fwd_ret | weight_sum |
|---|---:|---:|---:|
| 09:30:00 | null | null | 0 |
| 09:35:00 | null | null | 0 |
| 09:40:00 | null | null | 0 |
| 09:45:00 | -0.17 | null | 85 |
| 09:50:00 | -0.26 | null | 145 |

### The idea

Keep these five design principles in mind when fitting models with rheon.

**Every prediction and diagnostic is out-of-sample.** For every row, the model bank computes predictions and diagnostics using only what it learned from earlier rows, and learns from the current row afterward. See [DIAGNOSTICS.md](docs/DIAGNOSTICS.md) for what each diagnostic measures.

**Streams can be far larger than memory.** A model bank stores only its model state plus any rows waiting on an `embargo` or active window. To process Parquet files larger than RAM, open the query with `pl.scan_parquet("ticks/*.parquet")`, chain `.rheon.fit_predict(...)`, and finish with `.sink_parquet("fitted.parquet")` instead of `.collect()`. Avoid Polars operations like `sort`, an early `collect()`, or grouped `rolling` before the bank, because they materialize the entire input in memory ([What streams, and what does not](docs/explanation/chunk-invariance-and-streaming.md#what-streams-and-what-does-not)).

**Row order matters whenever a model decays or uses a clock.** With decay enabled, older rows carry less weight, and any spec with a `clock` rejects rows that move backward in time. If your rows are not already ordered, sort them in Polars before the bank. Because `sort` holds the entire input in memory, write larger-than-memory datasets to disk in clock order ahead of time. Without decay or a clock, closed-form and accumulation models give the same result in any row order ([Without a decay](docs/explanation/time-and-decay.md#without-a-decay); see [the models at a glance](docs/MODELS.md#the-models-at-a-glance) for each model's category).

**Features and targets can use streaming windows expressed in Polars.** Backward-looking features (such as a 1-minute time-weighted mean of the mid-price) are added as columns in the query before the bank. Forward-looking targets (such as the next minute's VWAP minus the mid-price) go directly into `targets` and are learned once that minute has elapsed. Window operators always require rows in clock order ([Make features that look back over the stream](docs/how-to/make-window-features.md)).

**A model bank runs three ways and gives identical numbers in all three.** You can run it inside a Polars query with `.rheon.fit_predict`, drive it chunk by chunk in your own Python loop with `ModelBank.fit_predict`, or run the standalone `rheon` command-line program with no Python at all. Guides cover each mode: [in a query](docs/how-to/run-a-bank-in-a-query.md), [in a Python loop](docs/how-to/run-a-bank-in-a-python-loop.md), and [from the command line](docs/how-to/run-a-bank-from-the-command-line.md).

### Terminology

rheon uses a few terms in specific ways. The [glossary](docs/GLOSSARY.md) defines the full vocabulary used across the documentation:

| term | meaning |
|---|---|
| **spec** | the configuration of one model: which model to fit, which columns it reads, and how it handles time (built by functions like `rp.spec.ewridge(...)`) |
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
| **tested** | 5,984 Rust tests and 25,967 Python cases (counted on 2026-12-02 via `#[test]` under `crates/` and `uv run pytest --collect-only -q`), checked against scikit-learn, statsmodels, river, and adversarial streams. CI runs on Linux and Windows on every push and weekly on macOS ([How the library is tested](docs/explanation/how-the-library-is-tested.md)). |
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
| size | 33 to 40 MB to download and 92 to 130 MB installed, by platform |

**On an x86-64 CPU without AVX2, install `rheon-compat` instead of `rheon`.** It comes from the same source and version, compiled for baseline x86-64 CPUs, and still imports as `rheon` so your code stays identical. Because both packages provide the `rheon` module, install only one at a time (`pip uninstall rheon`, then `pip install "rheon-compat[polars]"`). Several models run faster with AVX2, so prefer `rheon` wherever your CPU supports it ([What the x86-64 wheels need](docs/VERSIONS.md#what-the-x86-64-wheels-need)). `rheon-compat` ships ARM wheels identical to `rheon`'s. If your deployment already guarantees CPU compatibility and you want to skip the import-time check, set `RHEON_SKIP_CPU_CHECK=1`.

To build from a git checkout, install `uv` and a stable Rust toolchain ([CONTRIBUTING.md](CONTRIBUTING.md)), then run from the repository root:

```sh
uv sync
uv run maturin develop --release -m crates/rheon-py/Cargo.toml
```

The examples across the how-to, explanation, and reference guides use synthetic frames built by the script on [Example data](docs/EXAMPLE-DATA.md).

**You can run the same model bank directly from Rust without Python** via the `rheon-bank` crate in this repository. It takes input columns as plain Rust slices, returns output fields as plain vectors, and matches the Python package bit for bit because both execute the same engine. Specs load from JSON produced by `rheon.spec.to_json(specs)` or Python's `json.dumps` on a spec dictionary. Saved state files are byte-for-byte compatible with `ModelBank.save` and `ModelBank.load`. Because the crate is not published on crates.io, add it to `Cargo.toml` as a git dependency pinned to a release tag. Run `cargo doc -p rheon-bank --open` in a checkout to view its API and see which interfaces depend on the Polars version.

## What you can do with it

**[HIGHLIGHTS.md](docs/HIGHLIGHTS.md) walks through four complete end-to-end workflows:** multi-model selection, tracking model stability over time, multi-stage factor construction, and measuring correlations on asynchronous tick streams. Every workflow runs in a single bounded-memory pass at hundreds of thousands to millions of rows per second:

| task | what it does |
|---|---|
| automate a round of model selection | Fits exponentially weighted ridge regressions across many combinations of factors, targets, and half-lives (in both clock time and traded volume) alongside a factor regime-change detector. Runs in one bounded-memory pass over Parquet files larger than RAM, writing out-of-sample residuals, coefficients, online model selections, and regime markers to a single output file. |
| build a forward-looking signal and resume it | Builds a forward target (a 5-minute bounded reverse EWMA of the mid-price minus the current mid) and a backward feature (mid minus its 5-minute EWMA) on the fly. Feeds a first-stage ridge's out-of-sample residual into a second-stage robust Huber regression under a 5-minute embargo so no future data leaks, saves state partway through, and resumes bit-for-bit in a fresh Python process. |
| prediction intervals on late-arriving residuals | Builds adaptive 90% conformal prediction intervals when targets arrive ~30 seconds late, while flagging significant shifts in regression coefficients and feature correlations in the same pass, verified against planted ground-truth changes. |
| measure correlations on tick data | Computes correlations across asynchronous tick feeds with unaligned timestamps using refresh-time sampling, avoiding arbitrary fixed time grids that wash out true correlations. |

**[The capabilities index](docs/HIGHLIGHTS.md#capabilities) maps each feature used in those tasks to its exact code step and dedicated guide.** Together, the examples exercise [bounded EWMAs](docs/GLOSSARY.md#fitting-a-model) (exponentially weighted moving averages with a hard lookback cutoff) both forward and backward, `embargo`, two-stage regressions, and multi-spec grids in one pass. They also cover change detection, online out-of-sample model selection, streaming evaluation over large outputs, robust fits, and exact state resume. On tick data, they align asynchronous streams, build delayed-target prediction intervals, and fit local models along custom clocks such as traded volume.

## Where to go next

**Look up any feature in [the feature index](docs/FEATURES.md)** for a one-line summary and link covering every model, function, method, shared spec parameter, error, warning, environment variable, and command-line option.

**Browse the documentation map by task and page type.** Tutorials walk you from scratch to a working result; how-to guides solve one focused task; references document behavior completely; explanations cover the concepts and reasoning behind the design.

| you want to | tutorial | how-to | reference | explanation |
|---|---|---|---|---|
| run a bank over a stream, in a query, a loop or a job | [Fit a model bank over parquet files in a query](docs/tutorials/stream-from-parquet.md) | [in a query](docs/how-to/run-a-bank-in-a-query.md) · [in a Python loop](docs/how-to/run-a-bank-in-a-python-loop.md) · [from the command line](docs/how-to/run-a-bank-from-the-command-line.md) · [hand the output to Arrow](docs/how-to/hand-the-output-to-arrow.md) · [feed it from a database](docs/how-to/feed-a-bank-from-a-database.md) · [run it in Pathway](docs/how-to/run-a-bank-in-pathway.md) | [RUNNER.md](docs/RUNNER.md), the command line | [Chunk invariance and streaming](docs/explanation/chunk-invariance-and-streaming.md) · [Polars interfaces](docs/explanation/polars-interfaces.md) |
| choose a model and say what it reads | [A first fit](#a-first-fit) | [choose a model](docs/how-to/choose-a-model.md) · [one model per group](docs/how-to/fit-one-model-per-group.md) · [weight rows](docs/how-to/weight-rows.md) · [hold a row back](docs/how-to/hold-a-row-back.md) · [targets that go missing on different rows](docs/how-to/fit-targets-that-go-missing-on-different-rows.md) · [a count target](docs/how-to/fit-a-count-target.md) · [bound the coefficients](docs/how-to/bound-the-coefficients.md) | [MODELS.md](docs/MODELS.md): [the models at a glance](docs/MODELS.md#the-models-at-a-glance), [what every spec takes](docs/MODELS.md#what-every-spec-takes) and each model's entry · [OUTPUTS.md](docs/OUTPUTS.md), what each model writes | [Why every prediction is out-of-sample](docs/explanation/out-of-sample.md) · [rheon against scikit-learn](docs/explanation/against-scikit-learn.md) |
| follow time: a clock, a half-life, sessions and late targets | [Follow a local fit through a day](docs/tutorials/local-fit-with-a-clock.md) | [handle sessions, gaps and steps back](docs/how-to/handle-sessions-gaps-and-steps-back.md) · [put rows in clock order](docs/how-to/put-rows-in-clock-order.md) · [forget rows past a window](docs/how-to/forget-rows-past-a-window.md) · [fit locally along a feature](docs/how-to/fit-locally-along-a-feature.md) · [learn targets known late](docs/how-to/learn-targets-known-late.md) · [follow a level that moves](docs/how-to/follow-a-level-that-moves.md) | [What every spec takes: the clock](docs/MODELS.md#the-clock-and-its-units) | [Time and decay](docs/explanation/time-and-decay.md) |
| make features and targets from the stream | | [features that look back](docs/how-to/make-window-features.md) · [a target that looks ahead](docs/how-to/make-a-target-that-looks-ahead.md) · [scale a feature by its spread](docs/how-to/scale-a-feature-by-its-spread.md) · [weight rows by a robust scale](docs/how-to/weight-rows-by-a-robust-scale.md) · [align series that tick at their own times](docs/how-to/align-series-that-tick-at-their-own-times.md) · [fit on factor residuals](docs/how-to/fit-on-factor-residuals.md) | | [WINDOWS.md](docs/WINDOWS.md), the window operators |
| save a bank, resume it and serve from it | [Fit, save and serve a model bank](docs/tutorials/fit-save-and-serve.md) | [save a state](docs/how-to/save-a-state.md) · [resume from it](docs/how-to/resume-from-a-saved-state.md) · [resume a window run](docs/how-to/resume-a-window-run.md) · [serve from it](docs/how-to/serve-from-a-saved-state.md) · [read it without this library](docs/how-to/read-a-state-without-this-library.md) | [STATE-WORKFLOW.md](docs/STATE-WORKFLOW.md) | [A bank's state and resuming it](docs/explanation/state-and-resuming.md) |
| read what a bank learned | | [inspect a bank](docs/how-to/inspect-a-bank.md) · [find an output field](docs/how-to/find-an-output-field.md) · [read the coefficients](docs/how-to/read-the-coefficients.md) · [close groups and read their rows](docs/how-to/close-groups.md) · [keep a Gram per block](docs/how-to/fit-weekly-grams-in-one-pass.md) · [pool Grams](docs/how-to/pool-grams.md) · [repair a correlation matrix](docs/how-to/repair-and-score-a-correlation-matrix.md) · fit from a Gram: [a ridge](docs/how-to/fit-a-ridge-from-a-gram.md), [a Huber regression](docs/how-to/fit-huber-on-a-gram.md), [per-block coefficients](docs/how-to/fit-per-block-coefficients.md), [columns that hold across weeks](docs/how-to/select-columns-stably-over-weeks.md) · [check a fit is determined](docs/how-to/check-a-fit-is-determined.md) · [read Grams from saved files](docs/how-to/read-grams-from-saved-files.md) · [store a compact Gram](docs/how-to/store-a-compact-gram.md) | [OUTPUTS.md](docs/OUTPUTS.md) | [GRAM.md](docs/GRAM.md), fits from the Grams one pass leaves · [Grids, instances and slots](docs/explanation/grids-and-instances.md) |
| track moments, correlations, clusters and regimes | | [flag joint outliers](docs/how-to/flag-joint-outliers.md) · [track principal components](docs/how-to/track-principal-components.md) · [find which series leads](docs/how-to/find-which-series-leads.md) · [screen features against a target](docs/how-to/screen-features-against-a-target.md) · [track the average correlation](docs/how-to/track-the-average-correlation.md) · [a block's covariance from ticks](docs/how-to/estimate-a-blocks-covariance-from-ticks.md) · [keep `kmeans` centers on the data](docs/how-to/keep-kmeans-centers-on-the-data.md) · [choose `micro`'s `eps`](docs/how-to/choose-micro-eps.md) · [choose a covariance type](docs/how-to/choose-a-covariance-type.md) · [keep `hmm` states on their regimes](docs/how-to/keep-hmm-states-on-their-regimes.md) · [read a sequential test](docs/how-to/read-a-sequential-test.md) | [MODELS.md](docs/MODELS.md) · [REGIMES.md](docs/REGIMES.md), what the regime models find on data whose truth is known | [Series that tick at their own times](docs/explanation/asynchronous-series.md) |
| check the data and the model | | [check data quality](docs/how-to/check-data-quality.md) · [decide when a model is ready](docs/how-to/decide-when-a-model-is-ready.md) · [check the scale](docs/how-to/check-the-scale.md) · [detect a break](docs/how-to/detect-a-break.md) · [check standard errors](docs/how-to/check-standard-errors.md) · [find what a model misses](docs/how-to/find-what-the-model-misses.md) · [measure heavy tails](docs/how-to/measure-heavy-tails.md) · [find an influential row](docs/how-to/find-an-influential-row.md) · [check feature health](docs/how-to/check-feature-health.md) · [compare two models](docs/how-to/compare-two-models.md) · [evaluate an output frame](docs/how-to/evaluate-an-output-frame.md) · [put an interval on a prediction](docs/how-to/put-an-interval-on-a-prediction.md) · [check a two-stage fit](docs/how-to/check-a-two-stage-fit.md) · [test a detector on known truth](docs/how-to/test-a-detector-on-known-truth.md) | [DATA-QUALITY.md](docs/DATA-QUALITY.md), each finding · [DIAGNOSTICS.md](docs/DIAGNOSTICS.md), each diagnostic | [Warm-up and readiness](docs/explanation/warm-up-and-readiness.md) · [How the diagnostics work](docs/explanation/how-diagnostics-work.md) · [How the data quality checks work](docs/explanation/how-data-quality-checks-work.md) |
| choose a model's settings | | [with `grid_search`](docs/CALIBRATION.md) · [a ridge and a half-life](docs/how-to/choose-a-ridge-and-half-life.md) · [a Kalman filter's drift speed](docs/how-to/choose-a-kalman-drift-speed.md) · [a learning rate](docs/how-to/choose-a-learning-rate.md) · [`ftrl`'s penalties](docs/how-to/choose-ftrl-penalties.md) · [Holt's smoothing](docs/how-to/choose-holts-smoothing.md) · [columns on the lasso path](docs/how-to/choose-columns-on-the-lasso-path.md) · [a changepoint hazard](docs/how-to/choose-a-changepoint-hazard.md) · [among a grid, as the stream runs](docs/how-to/choose-among-a-grid-online.md) · [by hand](docs/how-to/choose-settings-by-hand.md) · [when `ewridge` solves](docs/how-to/choose-when-ewridge-solves.md) · [start from a prior fit](docs/how-to/start-from-a-prior-fit.md) · [blend each session with the long run](docs/how-to/blend-each-session-with-the-long-run.md) | [VALIDATION.md](docs/VALIDATION.md), where the defaults came from | [Grids, instances and slots](docs/explanation/grids-and-instances.md) · [The robust scale](docs/explanation/robust-scale.md) |
| make a run faster or smaller | | [set the chunk size](docs/how-to/set-the-chunk-size.md) · [use more cores](docs/how-to/use-more-cores.md) · [bound a run's memory](docs/how-to/bound-memory.md) · [fit hundreds of features](docs/how-to/fit-hundreds-of-features.md) | [PERFORMANCE.md](docs/PERFORMANCE.md), the measured costs | [Where the time and memory go](docs/explanation/where-the-time-and-memory-go.md) |
| upgrade, or trust the numbers | | [reproduce an earlier version's fit](docs/how-to/reproduce-an-earlier-versions-fit.md) | [VERSIONS.md](docs/VERSIONS.md), what each release may change | [How the library is tested](docs/explanation/how-the-library-is-tested.md) |

You can also browse the generated API reference at <https://rheon-dev.github.io/rheon/>, the complete document directory in [docs/README.md](docs/README.md), release notes in [CHANGELOG.md](CHANGELOG.md), the glossary in [GLOSSARY.md](docs/GLOSSARY.md), and [llms.txt](llms.txt) for coding agents ([llmstxt.org](https://llmstxt.org)).

## Models

rheon includes forty-seven models organized into five families, each answering a different kind of question about a stream. Shared parameters (clock, grouping, and warm-up gates) behave identically across every model ([What every spec takes](docs/MODELS.md#what-every-spec-takes)). If you are not sure where to begin, start with [Choose a model](docs/how-to/choose-a-model.md):

| family | the question it answers | its models |
|---|---|---|
| [Linear models](docs/MODELS.md#linear-models) | what will the target be? | `ewridge`, `rls`, `lasso`, `kalman`, `huber`, `quantile`, `sgd`, `pa`, `ftrl`, `glm`, `expectile`, `holt`, `ar`, `sarima`, `isotonic`, `krls`, `vector_ar`, `hoeffding_tree_regressor` |
| [Moments and correlation](docs/MODELS.md#moments-and-correlation) | how do these columns vary and move together? | `ew_cov`, `pca`, `ewm_moments`, `marginal`, `dependence`, `deco`, `rcov`, `audit`, `spectral`, `garch`, `dist_fit`, `dcc`, `realized`, `power_variation`, `tdigest`, `ddsketch` |
| [Clustering and classification](docs/MODELS.md#clustering-and-classification) | which group does this row belong to? | `kmeans`, `gmm`, `micro`, `ew_class`, `hoeffding_tree_classifier` |
| [Sequential tests and regimes](docs/MODELS.md#sequential-tests-and-regimes) | has something held, or changed, and which regime is the stream in? | `seqtest`, `corrchange`, `bocpd`, `hmm`, `hawkes` |
| [Bandits and anomaly detection](docs/MODELS.md#bandits-and-anomaly-detection) | which action should this row take, or is this row anomalous? | `bandit`, `half_space_trees`, `random_cut_forest` |

## What this is not

**rheon focuses on fitting models to rows that are already read and sorted in clock order.** Ingestion, joins, and sorting belong to Polars or an external streaming framework. A model bank can pull data from a database through Polars or run inside a stream processor. Because of [chunk invariance](docs/explanation/chunk-invariance-and-streaming.md), the chunk boundaries handed over by another engine never change the numerical outputs.

**When a spec uses a `clock`, sort rows by that column before passing them to the bank.** rheon does not buffer or reorder late-arriving rows. By default, a backward clock step raises an error naming the row. Two parameters override that behavior: `restart_after_step_back` resets the model when the backward jump exceeds a threshold, and `on_step_back="skip"` drops late rows (emitting null outputs, learning nothing, and incrementing `clock_backwards` in `ModelBank.summary()`). Skipped rows are discarded rather than reordered, so their targets are never learned. When resuming on input that overlaps rows already in a saved state, use `ModelBank.skip_learned` to drop the already-processed prefix ([Resume from a saved state](docs/how-to/resume-from-a-saved-state.md)). For targets whose values arrive after a delay, use [`embargo`](docs/how-to/learn-targets-known-late.md). Note that `clock`, `gap_cap`, `restart_after_step_back`, and `session` all describe time *within* an already-ordered stream, and none of them waits for out-of-clock rows.

rheon does provide five stream-preparation helpers in `rp.stream`:

- `rp.stream.merge` merges multiple clock-ordered streams (such as separate quote and trade files) into a single ordered stream without dropping rows.
- `rp.stream.refresh_time` aligns asynchronous series onto a shared refresh grid ([Align series that tick at their own times](docs/how-to/align-series-that-tick-at-their-own-times.md)).
- `rp.stream.bars` aggregates rows into tick, volume, dollar, or imbalance bars that close whenever a count or sum hits a threshold.
- `rp.stream.with_windows` evaluates `rp.ops` window operators over the clock ([Make features that look back over the stream](docs/how-to/make-window-features.md)). Available operators include exponentially weighted means, variances, quantiles, and moments, as well as rolling extrema, quantiles, and ranks, cross-sectional group means and ranks, seasonal profiles, STL decompositions, and clock steps and lags.
- `rp.stream.embargo` duplicates a stream's timeline so each row's target is learned after a fixed delay ([Learn targets known late](docs/how-to/learn-targets-known-late.md)).

Everything outside that core scope is intentionally left to Polars or other specialized tools:

| not provided | use instead |
|---|---|
| data connectors and ingestion | a Polars reader before the bank, such as `pl.scan_parquet`, or `pl.scan_arrow_c_stream` for databases ([Feed a bank from a database](docs/how-to/feed-a-bank-from-a-database.md)) |
| calendar-bucketed aggregations, custom rolling UDFs, and as-of or interval joins | Polars' `group_by_dynamic`, `rolling`, `join_asof`, or `join_where` before the bank, or a streaming engine such as [Pathway](https://pathway.com) |
| watermarks or late-arrival reordering (`on_step_back="skip"` only drops late rows) | sort rows into clock order before the bank using Polars' `sort` or your stream processor |
| distributed cluster execution | single-process multithreading across specs and groups ([Use more cores](docs/how-to/use-more-cores.md)) |

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for local build instructions, test commands, and contribution guidelines. Contributor guides also cover adding a new model ([EXTENDING.md](docs/EXTENDING.md)), what the test suite verifies ([TESTING.md](docs/TESTING.md)), cutting a release ([cut-a-release.md](docs/contributing/cut-a-release.md)), and the documentation style rules ([WRITING.md](docs/WRITING.md)).

rheon is licensed under Apache-2.0. To report a security vulnerability, see [SECURITY.md](SECURITY.md).
