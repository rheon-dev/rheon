<!-- kind: how-to -->
# Check a stream's data quality

Verify that an input stream can support a fit before trusting model outputs. Add an `audit` spec beside your models, run `bank.check()` after a pass, and fix every flagged fault in Polars before refitting.

## Prerequisites

Before running these steps, make sure you have:

- rheon installed with Polars. The first example generates its own data, and [Check that it worked](#check-that-it-worked) reuses it. [Find a duplicated column](#find-a-duplicated-column) and [Read every group as one stream](#read-every-group-as-one-stream) use `df` from [Example data](../EXAMPLE-DATA.md).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) for each model you mean to fit, along with its [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) and [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns.
- NumPy (`pip install "rheon[polars,numpy]"`), which the examples use to build synthetic data and which `bank.check()` needs for its two [Gram](../GLOSSARY.md#fitting-a-model)-based checks (`collinear` and `leakage`). Without NumPy, `check()` reports a single [`not_checked`](../DATA-QUALITY.md#not_checked) finding covering those two checks.

## Run the check after a pass

A model learns from whatever numbers arrive. It cannot warn you that `-999` marks an unmeasured entry, that a frozen feed is carrying forward its last quote, or that you passed a raw price level instead of a change. While [diagnostics](../DIAGNOSTICS.md) ask whether a model is performing well, `bank.check()` asks whether the stream itself can support a fit. Because it reads only what the [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) already kept during the pass, calling it adds no overhead to the run. Adding an `audit` spec beside your models records column-level statistics that models do not track — sentinels, frozen feeds, heavy tails, and clock spacing — in roughly 14 KiB of state per column.

1. **Add an `audit` spec to the bank beside your models** with `rheon.spec.audit(name, columns=[...])`. Pass every feature, every target, and the same [clock](../GLOSSARY.md#time) settings your models use. An audit fits no model and produces no predictions.
2. **Stream the data through the bank.** Call `bank.fit(query)` to keep only the [state](../GLOSSARY.md#saving-and-serving), or `bank.fit_predict_batches(query)` if you also want per-row predictions.
3. **Call `bank.check()`.** It returns one finding per problem, ordered from most to least severe.
4. **Clean each fault in Polars before the bank.** Each finding's `message` explains what went wrong, suggests a fix for most codes, and links directly to the matching section of [DATA-QUALITY.md](../DATA-QUALITY.md) named by `code`.

This script plants three faults in a synthetic quote stream — `-999` sentinels in `x1`, a constant `x2`, and 30% nulls in `x3` — then runs a ridge regression alongside an `audit` spec:

<details>
<summary>Generate synthetic input data (<code>quotes.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 20,000 one-second quotes with three planted data-quality faults.
rng = np.random.default_rng(1)
n = 20_000
x0, x1, x3 = rng.standard_normal((3, n))
y = 1.0 * x0 + 0.5 * x1 + 0.2 * x3 + rng.standard_normal(n)
pl.DataFrame(
    {
        "t": np.arange(n, dtype=float),
        "x0": x0,
        "x1": np.where(rng.random(n) < 0.05, -999.0, x1),  # -999 sentinel on 5% of rows
        "x2": np.full(n, 1.0),  # constant feature on every row
        "x3": np.where(rng.random(n) < 0.3, np.nan, x3),  # null on 30% of rows
        "y": y,
    }
).fill_nan(None).write_parquet("quotes.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

quotes = pl.scan_parquet("quotes.parquet")

# 1. Pair an audit spec with a ridge spec sharing the same clock settings.
features = ["x0", "x1", "x2", "x3"]
audit = rp.spec.audit("audit", columns=[*features, "y"], clock="t", gap_cap=5.0)
model = rp.spec.ewridge(
    "ridge", targets=["y"], features=features, clock="t", gap_cap=5.0, half_life=600.0
)
bank = rp.ModelBank([audit, model])
bank.fit(quotes)  # 2. stream all rows lazily, retaining only bank state

# 3. Inspect findings sorted by severity and print the top finding's remedy.
findings = bank.check()  # one row per finding, worst first
shown = findings.select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)
print(findings.row(0, named=True)["message"])  # diagnostic explanation and DATA-QUALITY.md link
```

```text
warning constant audit x2 0.0
warning sentinel audit x1 0.0464
warning constant ridge x2 0.0
warning missing ridge x3 0.3
info heavy_tails audit x1 951.0
info missing audit x3 0.3
column 'x2' took one value (1) on every usable row of the stream: as a feature it is collinear with the intercept, and as a target there is nothing to learn. See https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md#constant
```

## Read the findings

**Each row represents one finding, sorted worst first.** `severity` is `error` (the model cannot learn), `warning` (the fit is unreliable), or `info` (worth inspecting, though often expected). `code` names the check (`missing`, `constant`, `collinear`, `leakage`, and so on). `spec`, `group`, and `column` pinpoint where the fault occurred, `value` sits beside its `threshold`, and `message` explains the problem and links to [DATA-QUALITY.md](../DATA-QUALITY.md). See the [`ModelBank.check`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check) docstring for the complete list of codes and thresholds.

**`value` reports the measured quantity on usable inputs.** Depending on the check, it holds the missing fraction, the share of the most common value, a standard deviation of 0, the farthest robust z-score, or the share of a column's squared deviation that one value holds. Checks enforce the exact same usable numeric range as models ([the range of numbers](../DATA-QUALITY.md#the-range-of-numbers)):

- In features and targets, NaN, ±inf, and magnitudes above `1e100` count as [null](../GLOSSARY.md#the-model-bank-and-what-it-reads).
- In a weight column, usable values are exact `0` or finite magnitudes between `1e-100` and `1e100`. Nonzero weights below `1e-100` in magnitude (positive or negative) count as null, just as values past `1e100` do, so the bank skips those rows and counts them as missing in its summary.
- In a float clock column, values exceeding `1e100` in magnitude are refused row by row (just like null, NaN, and infinite clocks), and a `label_clock` value past `1e100` never arrives.

**Each finding identifies which spec detected it.** In this output, `audit` catches every planted fault: `x2` is constant, `-999` accounts for 4.6% of `x1`, and `x3` is missing on 30% of rows. The ridge spec catches the constant and missing features, but cannot flag `-999` because models treat in-range sentinels as ordinary numbers. That sentinel also triggers `heavy_tails` on `x1` at 951 robust standard deviations from the median (where one robust standard deviation equals `1.4826` times the median absolute deviation).

**An audit and a model can assign different severities to the same column.** Here `audit` reports `x3`'s gaps as `info`, whereas `ridge` reports them as `warning`. An audit does not know column roles — gaps in a target are often intentional, whereas a null feature skips the entire row.

**One wild value is reported with no `audit` spec.** Every bank keeps each column's count, mean, spread and range, so `check()` says when one value holds most of a column's spread, on whatever row it came: a unit slip or a placeholder, often. The [`dominant_value`](../DATA-QUALITY.md#dominant_value) message gives the value, how far off it is and the Polars expression that finds its row. If the value is wrong, correct or null it and fit a new bank; if it is real, give the spec a finite `half_life` or transform the column. It reads one value only: an `audit` spec looks for several.

**`check()` inspects only groups that remain open.** Any group closed via `group_close` has already left the bank, so no model finding comes from it. Because `audit` refuses `group_close`, an audit spec still covers every group in the stream.

## Find a duplicated column

Pass `pairs=True` to an `audit` spec to track pairwise correlations and exact-equality rates across its columns. `bank.check()` uses those counts to emit [`duplicate`](../DATA-QUALITY.md#duplicate) findings.

1. **Enable `pairs=True` on the audit spec** and include all columns you suspect may duplicate one another in `columns`.
2. **Stream the data through the bank.**
3. **Call `bank.check()`.** Each duplicated column produces a `duplicate` finding per group where it appears.

This script adds a noisy cents-scaled copy of `x0` to `df` from [Example data](../EXAMPLE-DATA.md), audits each stock with `pairs=True`, and prints every finding. It reuses `np` and `rp` from [Run the check after a pass](#run-the-check-after-a-pass):

```python
# Plant a scaled, slightly noisy duplicate of x0 across all four stocks.
rng = np.random.default_rng(2)
copied = df.with_columns(x0_cents=pl.col("x0") * 100 + pl.Series(rng.normal(0.0, 0.01, df.height)))
audit = rp.spec.audit("audit", columns=["x0", "x1", "x0_cents", "y"], clock="t", gap_cap=300.0,
                      pairs=True, group="stock_id")
bank = rp.ModelBank([audit])
bank.fit_predict(copied)                          # audit output contains only weight_sum
problems = bank.check()                           # checks sentinel, frozen, few_values, random_walk, heavy_tails, duplicate, ...
for row in problems.select("severity", "code", "group", "column").iter_rows():
    print(*row)
```

```text
warning duplicate b0 x0_cents
warning duplicate b1 x0_cents
warning duplicate b2 x0_cents
warning duplicate b3 x0_cents
```

## Read every group as one stream

Call `bank.audit()` to inspect the raw statistics behind `bank.check()`. Its [docstring](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.audit) defines every column in the returned table.

1. **Call `bank.audit()`** for one row per [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) and column. Pass `table="pairs"` for one row per group and column pair, or `table="clock"` for per-group clock diagnostics.
2. **Pass `pooled=True` to combine all groups into one stream.** Counts merge exactly, moments merge to floating-point rounding, and distinct counts past `distinct_cap` plus medians merge within the accuracy bounds documented on [`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit).

This script reads the per-stock and pooled audit tables from [Find a duplicated column](#find-a-duplicated-column) and checks the pooled mean of `x0` against NumPy on `df` from [Example data](../EXAMPLE-DATA.md):

```python
columns = bank.audit()                            # one row per (group, column)
pairs = bank.audit(table="pairs")                 # one row per (group, column pair)
clock = bank.audit(table="clock")                 # one row per group: duplicate stamps, gaps, step spread
everything = bank.audit(pooled=True)              # merge all four groups into one stream
x0 = everything.filter(pl.col("column") == "x0").row(0, named=True)
print("rows per stock:", columns.filter(pl.col("column") == "x0")["rows_fed"].to_list())
print(f"pooled: {x0['rows_fed']} rows, mean {x0['mean']:.6f}; numpy over df: {np.mean(df['x0'].to_numpy()):.6f}")
```

```text
rows per stock: [100, 100, 100, 100]
pooled: 400 rows, mean -0.036620; numpy over df: -0.036620
```

## Count a column's distinct values past the cap

By default, an audit tracks exact distinct values up to `distinct_cap` (256), after which `n_unique` becomes null. High-cardinality columns such as account or instrument IDs exceed 256 almost immediately, hiding feed faults that begin repeating a handful of IDs. Enabling a HyperLogLog++ sketch estimates cardinality in a fixed `2^p` bytes per column with relative standard error near `1.04 / sqrt(2^p)`. See [`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit) for exact sizing and error bounds.

1. **Set `distinct_precision=p`** between 8 and 16. At `p = 12`, the sketch uses 4 KiB per column with roughly 1.6% error. `bank.audit()` adds `approx_n_unique` beside `n_unique`, and each output row gains `approx_n_unique_<col>`, evaluated before the current row enters the sketch.
2. **Add `distinct_window_rows=W` (or `distinct_window_size=` in clock units) to monitor recent cardinality.** Only the distinct-value sketch is limited to that window. All other audit statistics remain over the full stream. Pair a whole-stream audit with a windowed audit if you need both counts.
3. **Stream with `bank.fit_predict_batches(query)`** to keep per-row outputs, and inspect the whole-stream total with `bank.audit(spec=name)`.
4. **Watch the per-row windowed count.** A sharp drop below its normal level flags a feed that has collapsed onto a small repeating set of values.

This script simulates trades across 5,000 accounts until row 15,000, when a faulty feed begins cycling through only 20 accounts, and tracks both full-stream and 1,000-row cardinality:

```python
# Generate 20,000 trades: 5,000 active accounts until row 15,000, then only 20 repeating accounts.
rng = np.random.default_rng(3)
n = 20_000
account = rng.integers(0, 5_000, n)
account[15_000:] = rng.integers(0, 20, n - 15_000)
pl.DataFrame({"t": np.arange(n, dtype=float), "account": account.astype(float)}).write_parquet("trades.parquet")
trades = pl.scan_parquet("trades.parquet")

# 1 and 2. Run a full-stream HyperLogLog++ sketch alongside a 1,000-row windowed sketch.
whole = rp.spec.audit("whole", columns=["account"], clock="t", gap_cap=5.0, distinct_precision=12)
recent = rp.spec.audit("recent", columns=["account"], clock="t", gap_cap=5.0, distinct_precision=12,
                       distinct_window_rows=1_000)
bank = rp.ModelBank([whole, recent])
out = pl.concat(bank.fit_predict_batches(trades))

# 3. Compare the full-stream sketch estimate against Polars' exact in-memory count.
counts = bank.audit(spec="whole").row(0, named=True)
exact = trades.select(pl.col("account").n_unique()).collect().item()
print(f"n_unique {counts['n_unique']}, approx_n_unique {counts['approx_n_unique']}, exact {exact}")

# 4. Sample the trailing 1,000-row distinct account count every 2,500 rows.
window = out.select("t", pl.col("recent").struct.field("approx_n_unique_account"))
for t, count in window.gather_every(2_500, offset=2_500).iter_rows():
    print(f"row {t:>6.0f}: {count:>4} accounts in the last 1,000 rows")
```

```text
n_unique None, approx_n_unique 4678, exact 4779
row   2500:  909 accounts in the last 1,000 rows
row   5000:  905 accounts in the last 1,000 rows
row   7500:  911 accounts in the last 1,000 rows
row  10000:  916 accounts in the last 1,000 rows
row  12500:  911 accounts in the last 1,000 rows
row  15000:  908 accounts in the last 1,000 rows
row  17500:   20 accounts in the last 1,000 rows
```

Because `account` exceeds `distinct_cap` (256), `n_unique` is null. The sketch estimates 4,678 accounts against the exact 4,779 (2.1% low, near its theoretical standard error). Before row 15,000, the 1,000-row window holds roughly 910 accounts (the expectation for 1,000 draws from 5,000 accounts is 906). Row 15,000 reflects only the rows before the fault, and by row 17,500 the window drops cleanly to 20 accounts.

## Key parameters

Control what `rp.spec.audit` tracks and how `bank.audit()` reports it with these main parameters:

| parameter | default | effect |
|---|---|---|
| `columns` | required | Lists every feature and target column to audit; `audit` takes `columns` instead of `features` and `targets`. |
| `pairs` | `False` | Tracks pairwise correlations and exact-equality counts so `bank.check()` can emit `duplicate` findings (`O(k²)` state). |
| `distinct_cap` | `None` (`256`) | Exact distinct-value counter cap per column (1 to 65,536); past this cap `n_unique` becomes null. |
| `distinct_precision` | `None` (off) | Enables a HyperLogLog++ sketch at precision `8` to `16` (`2^p` bytes per column) and emits `approx_n_unique`. |
| `distinct_window_rows` / `distinct_window_size` | `None` | Limits only the HyperLogLog++ sketch to a trailing row count or clock span; mutually exclusive and needs `distinct_precision`. |
| `pooled` (on `bank.audit`) | `False` | Merges all active groups into one combined stream summary. |

## Check that it worked

**Apply your fixes in Polars, refit on a new bank, and call `check()` again.** Resolved faults disappear from the table. Here, converting `-999.0` to null causes the model to skip unmeasured rows, and dropping `x2` removes the constant feature. This script reuses `quotes` from [Run the check after a pass](#run-the-check-after-a-pass):

```python
fixed = quotes.with_columns(x1=pl.when(pl.col("x1") == -999.0).then(None).otherwise(pl.col("x1")))   # convert -999 sentinel to null
kept = ["x0", "x1", "x3"]                                                                         # drop constant feature x2
bank = rp.ModelBank([
    rp.spec.audit("audit", columns=[*kept, "y"], clock="t", gap_cap=5.0),
    rp.spec.ewridge("ridge", targets=["y"], features=kept, clock="t", gap_cap=5.0, half_life=600.0),
])
bank.fit(fixed)
for row in bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)).iter_rows():
    print(*row)
```

```text
warning missing ridge x3 0.3
info missing audit x3 0.3
```

The sentinel, its heavy tail, and the constant feature are all gone. Only `x3`'s gaps remain because we left them untouched.

| what you see | what it means | what to do |
|---|---|---|
| `not_checked` finding for `collinear` or `leakage` | NumPy is not installed, so Gram-based checks were skipped | install `rheon[polars,numpy]` and run `bank.check()` again |
| `audit` reports `info` while a model reports `warning` on the same column | `audit` does not know feature vs. target roles, whereas models skip rows on null features | clean feature nulls first; see [Null values](../DATA-QUALITY.md#null-values) |
| `n_unique` is null in `bank.audit()` | column cardinality exceeded `distinct_cap` (256 by default) | set `distinct_precision=12` to read `approx_n_unique` past the cap |
| `ValueError` refusing `half_life`, `weight`, or `group_close` on `audit` | `audit` counts every row undecayed across all groups | omit those options on `audit`, and include any weight column in `columns` |

To monitor feature drift, correlation changes, or missingness row by row during a run instead of auditing after a pass, switch to `emit_feature_health=True` in [Check feature health](check-feature-health.md) or watch feed cadence in [Watch a feed's timing](watch-a-feeds-timing.md).

## Next steps

Extend this workflow with related guides and references:

- [Data quality reference](../DATA-QUALITY.md) — every finding code, threshold, and remedy.
- [`audit` model reference](../models/covariance-and-moments.md#audit--what-a-streams-columns-hold) — exact algorithms, sketch bounds, and memory footprint.
- [Output fields for `audit`](../OUTPUTS.md#audit) — per-row fields emitted when `distinct_precision` is set.
- [How data quality checks work](../explanation/how-data-quality-checks-work.md) — why each check runs from bank state without re-scanning rows.
