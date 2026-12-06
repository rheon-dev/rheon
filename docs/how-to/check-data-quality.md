<!-- kind: how-to -->
# Check a stream's data quality

This how-to is for anyone who has fitted a model bank on a stream and
wants to know whether the data can be learned from at all. It runs
`bank.check()` after a pass, with an `audit` spec beside the models, and
acts on what it finds.

## Prerequisites

These steps need the library and a stream to check:

- rheon installed with Polars. The first recipe builds its own data, and the
  recipe in [Check that it worked](#check-that-it-worked) reuses it. The
  recipes in [Find a duplicated column](#find-a-duplicated-column) and
  [Read every group as one stream](#read-every-group-as-one-stream) use
  `df` from
  [Example data](../EXAMPLE-DATA.md).
- A [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) for each
  model you mean to fit, and the
  [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) and
  [target](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns it
  reads.
- numpy, which the recipes use to make their data, and which the two
  checks that read a [Gram](../GLOSSARY.md#fitting-a-model), `collinear`
  and `leakage`, need. Install it with
  `pip install "rheon[polars,numpy]"`. Without it, `check()` gives a
  [`not_checked`](../DATA-QUALITY.md#not_checked) finding in their place.

## Run the check after a pass

A model fitted on a stream fits whatever it is given. It cannot tell you
that a column is `-999` where it was not measured, or that a feed stopped
and its last value was carried forward. Nor can it tell you that a feature
is a price level where a change was meant. `bank.check()` reads what a
[model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) kept during
a pass and lists what is wrong with the data. The
[diagnostics](../DIAGNOSTICS.md) ask whether a model is working, and
`check()` asks whether the data can be learned from at all. It reads only
what the bank kept, adding no work to the run. Call it after a first pass
and before trusting a fit. An `audit` spec
counts what no model keeps, such as sentinel values, frozen feeds, heavy
tails and the clock's spacing, in about 14 KiB of state a column.

1. **Put an `audit` spec in the bank beside the models,** with
   `rheon.spec.audit(name, columns=[...])`. Give it every feature and the
   target, and the models' [clock](../GLOSSARY.md#time) keywords. An audit
   fits nothing and predicts nothing.
2. **Fit the bank over the stream,** with `bank.fit(query)` to learn from
   every row and keep only the [state](../GLOSSARY.md#saving-and-serving),
   or with `bank.fit_predict_batches(query)` to keep each row's
   prediction too.
3. **Call `bank.check()`.** It returns one row per problem, the worst
   first.
4. **Fix each finding with Polars, in the query before the bank.** Each
   finding's `message` says what is wrong and, for most codes, what to do.
   It ends with a link to the
   section of [docs/DATA-QUALITY.md](../DATA-QUALITY.md) that its `code`
   names. That section shows what the problem does to each model and how to
   fix it.

Here is a stream with three faults planted, fitted by a ridge regression
with an audit beside it. `x1` is `-999` where it was not measured, `x2` is
the same value on every row, and `x3` is null on 30% of the rows. This
code builds its own data:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Quotes, a row a second, with the three faults planted.
rng = np.random.default_rng(1)
n = 20_000
x0, x1, x3 = rng.standard_normal((3, n))
y = 1.0 * x0 + 0.5 * x1 + 0.2 * x3 + rng.standard_normal(n)
pl.DataFrame(
    {
        "t": np.arange(n, dtype=float),
        "x0": x0,
        "x1": np.where(rng.random(n) < 0.05, -999.0, x1),  # -999 where it was not measured
        "x2": np.full(n, 1.0),  # one value on every row
        "x3": np.where(rng.random(n) < 0.3, np.nan, x3),  # null on 30% of the rows
        "y": y,
    }
).fill_nan(None).write_parquet("quotes.parquet")
quotes = pl.scan_parquet("quotes.parquet")

# 1. An audit beside a ridge regression, both fitted over the stream.
features = ["x0", "x1", "x2", "x3"]
audit = rp.spec.audit("audit", columns=[*features, "y"], clock="t", gap_cap=5.0)
model = rp.spec.ewridge(
    "ridge", targets=["y"], features=features, clock="t", gap_cap=5.0, half_life=600.0
)
bank = rp.ModelBank([audit, model])
bank.fit(quotes)  # 2. learn from every row; keep only the state

# 3. The findings, and the advice the worst one gives.
findings = bank.check()  # one row per problem, the worst first
shown = findings.select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)
print(findings.row(0, named=True)["message"])  # what is wrong, and the section of DATA-QUALITY.md on it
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

**Each finding is a row, the worst first.** Its `severity` is `error` (the
model cannot learn), `warning` (the fit is unreliable) or `info` (worth
knowing, and often fine). Its `code` names the check, such as `missing`,
`constant`, `collinear` or `leakage`. The `spec`, `group` and `column` say
where it was found, the measured `value` sits beside its `threshold`, and
the `message` says what is wrong and, for most codes, what to do. The guide
[docs/DATA-QUALITY.md](../DATA-QUALITY.md) lists every code under the problem it belongs to, and the docstring of
[`ModelBank.check`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check)
lists every check with its threshold.

**A finding's `value` gives the number measured,** here the share
missing, the share of the commonest value, a standard deviation of 0, or
the robust z of the farthest value. Each check reads the values a model can learn
from. Like a model, it counts NaN, ±inf and any magnitude above `1e100` as
[null](../GLOSSARY.md#the-model-bank-and-what-it-reads).

**Each finding names the spec that found it.** In the recipe, the audit
sees every fault: `x2` is constant, `-999` is 4.6% of `x1`'s values, and
`x3` is missing on 30% of the rows. The ridge regression sees the two
faults it can measure, the constant feature and the missing one. It cannot
see the sentinel, because to a model `-999` is a number like any other.
The sentinel also gives `x1` heavy tails: one value 951 robust standard
deviations from the median (a robust standard deviation is the median
absolute deviation times 1.4826).

**The audit and the model can give one fault different severities.** The
audit reports `x3`'s gaps as `info`, and the model as a `warning`. An
audit knows no roles, and a gap in a target can be a design, where a gap
in a feature skips the row.

**`check()` reads only the groups still open.** A group closed under
`group_close` has left the bank with its sums, so no finding comes from
it. An audit refuses `group_close`, so an audit's findings cover every
group.

## Find a duplicated column

An audit given `pairs=True` keeps each pair of columns' correlation and
the rows on which the two are equal. `bank.check()` reads them for its
[`duplicate`](../DATA-QUALITY.md#duplicate) finding.

1. **Give the audit `pairs=True`,** with the columns you suspect among
   its `columns`.
2. **Fit the bank over the stream.**
3. **Call `bank.check()`.** A duplicated column gives a `duplicate` row
   for each group in which it was found.

This code adds to
`df` a copy of `x0` in cents, recorded with a little noise of its own,
audits it per stock, and prints what `check()` finds. It uses `df` from
[Example data](../EXAMPLE-DATA.md), and `np` and `rp` from the
code in [Run the check after a pass](#run-the-check-after-a-pass):

```python
# x0 again, in cents and with a little noise: a duplicate planted in each of the four stocks.
rng = np.random.default_rng(2)
copied = df.with_columns(x0_cents=pl.col("x0") * 100 + pl.Series(rng.normal(0.0, 0.01, df.height)))
audit = rp.spec.audit("audit", columns=["x0", "x1", "x0_cents", "y"], clock="t", gap_cap=300.0,
                      pairs=True, group="stock_id")
bank = rp.ModelBank([audit])
bank.fit_predict(copied)                          # the output record holds weight_sum alone
problems = bank.check()                           # sentinel, frozen, few_values, random_walk, heavy_tails, duplicate, ...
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

`bank.audit()` reads the audit's counts as a table, and its
[docstring](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.audit)
defines each column.

1. **Call `bank.audit()`.** It returns one row per
   [group](../GLOSSARY.md#the-model-bank-and-what-it-reads) and column.
   `table="pairs"` gives one row per group and pair of columns, and
   `table="clock"` one row per group for the clock.
2. **Call `bank.audit(pooled=True)` to read every group as one stream.**
   Groups merge into one audit: the counts exactly, the moments to rounding,
   and the repeats past `distinct_cap` and the median within the bounds the
   docstring of
   [`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit)
   gives.

This code reads the audit of [Find a
duplicated column](#find-a-duplicated-column) per stock and pooled, and
holds the pooled mean of `x0` to numpy's over all of `df`'s rows. It uses
`bank` from that code and `df` from
[Example data](../EXAMPLE-DATA.md):

```python
columns = bank.audit()                            # one row per (group, column)
pairs = bank.audit(table="pairs")                 # one row per (group, pair of columns)
clock = bank.audit(table="clock")                 # one row per group: duplicate stamps, gaps, the steps' spread
everything = bank.audit(pooled=True)              # the four groups as one stream
x0 = everything.filter(pl.col("column") == "x0").row(0, named=True)
print("rows per stock:", columns.filter(pl.col("column") == "x0")["rows_fed"].to_list())
print(f"pooled: {x0['rows_fed']} rows, mean {x0['mean']:.6f}; numpy over df: {np.mean(df['x0'].to_numpy()):.6f}")
```

```text
rows per stock: [100, 100, 100, 100]
pooled: 400 rows, mean -0.036620; numpy over df: -0.036620
```

## Count a column's distinct values past the cap

An audit counts a column's distinct values exactly up to `distinct_cap`,
256 by default. Past it, `n_unique` is null. A column of account or
instrument ids passes the cap at once, and a feed that starts repeating a
few ids is a fault no model sees. A HyperLogLog++ sketch counts the
distinct values in a fixed `2^p` bytes a column, with a relative standard
error of about `1.04 / sqrt(2^p)`. The docstring of
[`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit)
gives its estimate and its memory.

1. **Give the audit `distinct_precision=p`,** from 8 to 16. At 12 the
   sketch takes 4 KiB a column, and its error is about 1.6%.
   `bank.audit()` gains `approx_n_unique` beside `n_unique`, and each
   output row gains `approx_n_unique_<col>`, read before the row joins
   the sketch.
2. **To count over recent rows only, add `distinct_window_rows=W`,** or
   `distinct_window_size=` for a span of the clock. The sketch then counts
   the values in the window before each row, and the audit's other counts
   stay over the whole stream. Use a second audit for the window, so the
   first keeps the whole stream's count.
3. **Fit the bank with `bank.fit_predict_batches(query)`,** which keeps
   each row's output, and read the whole stream's count with
   `bank.audit(spec=name)`.
4. **Read each row's windowed count.** A count that falls far below its
   usual level marks a feed that repeats a few values.

This code makes trades from 5,000 accounts, with a feed that repeats 20 of
them from row 15,000, and counts the accounts over the whole stream and
over the last 1,000 rows:

```python
# Trades, a row a second: 5,000 accounts until row 15,000, then a feed that repeats 20 of them.
rng = np.random.default_rng(3)
n = 20_000
account = rng.integers(0, 5_000, n)
account[15_000:] = rng.integers(0, 20, n - 15_000)
pl.DataFrame({"t": np.arange(n, dtype=float), "account": account.astype(float)}).write_parquet("trades.parquet")
trades = pl.scan_parquet("trades.parquet")

# 1 and 2. A sketch over the whole stream, and one over the last 1,000 rows.
whole = rp.spec.audit("whole", columns=["account"], clock="t", gap_cap=5.0, distinct_precision=12)
recent = rp.spec.audit("recent", columns=["account"], clock="t", gap_cap=5.0, distinct_precision=12,
                       distinct_window_rows=1_000)
bank = rp.ModelBank([whole, recent])
out = pl.concat(bank.fit_predict_batches(trades))

# 3. The whole stream's count, beside the exact count Polars makes in memory.
counts = bank.audit(spec="whole").row(0, named=True)
exact = trades.select(pl.col("account").n_unique()).collect().item()
print(f"n_unique {counts['n_unique']}, approx_n_unique {counts['approx_n_unique']}, exact {exact}")

# 4. Each row's count over the 1,000 rows before it, every 2,500 rows.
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

The column passed the cap of 256, so `n_unique` is null. The sketch reads
4,678 accounts against the exact 4,779, 2.1% low, near its standard error.
The window reads about 910 accounts on each row before row 15,000, where
1,000 draws from 5,000 accounts give 906 on average. Row 15,000 reads the
rows before the fault. By row 17,500 the window reads 20, the accounts the
faulty feed repeats.

## Check that it worked

**Fix the query, run the pass again on a bank that starts with nothing
learned, and call `check()` again.** A fault that is fixed gives no
finding. Here the sentinel is made null, so the model skips those rows,
and the constant feature is left out. This code uses `quotes` from the
code in [Run the check after a
pass](#run-the-check-after-a-pass):

```python
fixed = quotes.with_columns(x1=pl.when(pl.col("x1") == -999.0).then(None).otherwise(pl.col("x1")))   # the sentinel made null
kept = ["x0", "x1", "x3"]                                                                         # the constant x2 left out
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

The sentinel, its heavy tail and the constant feature give no finding.
`x3`'s gaps remain, since the fix leaves them: [Null
values](../DATA-QUALITY.md#null-values) compares the ways to handle a
feature missing on many rows.
