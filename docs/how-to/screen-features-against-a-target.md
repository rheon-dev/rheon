<!-- kind: how-to -->
# Screen features against a target

Screen hundreds or thousands of features against one or more targets in a single streaming pass with `marginal`. Rank linear relationships by t-statistic, adjust sample counts when rows are serially correlated, uncover nonlinear shapes with streaming bins, and protect thin bins from isolated spikes using Huber location estimates.

## Prerequisites

Prepare the environment and input columns before screening:

- rheon installed with Polars, plus NumPy to generate the example streams.
- A stream holding numeric [features](../GLOSSARY.md#the-model-bank-and-what-it-reads) and one or more [targets](../GLOSSARY.md#the-model-bank-and-what-it-reads) (no column can serve as both). Because each pair keeps its own two-column covariance, per-row work scales linearly as `O(p·T)` for `p` features and `T` targets—easily handling thousands of features.
- A [half-life](../GLOSSARY.md#time), or `half_life=float("inf")` to weigh all rows equally ([Time and decay](../explanation/time-and-decay.md)).

## Rank the pairs

Rank pairs by `|t_stat|` rather than treating `t_stat` as a calibrated p-value. Stream rows are rarely independent or Gaussian, and picking the top values out of hundreds of pairs guarantees that pure noise crosses single-test thresholds.

1. **Build a `marginal` spec** naming the target columns and every feature to screen.
2. **Create a [model bank](../GLOSSARY.md#the-model-bank-and-what-it-reads) with `rp.ModelBank([screen])`.**
3. **Run `bank.fit(...)` over the stream.** On each row `marginal` emits only `weight_sum`, so `fit` learns every pair's statistics in state without writing a wide per-row frame.
4. **Extract the summary with `bank.marginal(name)` and sort by `|t_stat|`.** The returned frame holds one row per `(feature, target)` pair with moments, `corr`, `beta`, `t_stat`, and `n_kish` (Kish's effective count of rows). See [`ModelBank.marginal`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal) for every column definition.

This example builds 200 features where three drive the target linearly and one (`f150`) enters through `|x|`, then prints the top five pairs ranked by `|t_stat|`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Build 200 features: three drive y linearly, f150 enters as a V-shape (|x|), and 196 are pure noise.
rng = np.random.default_rng(2)
n, p = 4_000, 200
x = rng.standard_normal((n, p))
y = x[:, [7, 42, 99]] @ np.array([0.5, -0.4, 0.3]) + 0.6 * np.abs(x[:, 150]) + rng.standard_normal(n)
features = [f"f{j}" for j in range(p)]
pl.DataFrame(x, schema=features).with_columns(y=y).write_parquet("screen.parquet")

# Fit every (feature, target) pair in one pass and rank by |t_stat|.
screen = rp.spec.marginal("screen", targets=["y"], features=features, half_life=float("inf"))   # 1. screen all pairs
bank = rp.ModelBank([screen])                                                # 2. create model bank
bank.fit(pl.scan_parquet("screen.parquet"))                                  # 3. learn stream into state only
table = bank.marginal("screen").sort(pl.col("t_stat").abs(), descending=True)   # 4. extract and rank pairs
for r in table.head(5).iter_rows(named=True):
    print(f"{r['feature']}: corr {r['corr']:+.2f}, t_stat {r['t_stat']:+.1f}")
```

```text
f7: corr +0.40, t_stat +27.8
f42: corr -0.30, t_stat -20.2
f99: corr +0.24, t_stat +15.4
f198: corr -0.05, t_stat -3.1
f81: corr -0.05, t_stat -2.9
```

The three linear features lead in the exact order of their true slopes, while the strongest of the remaining 197 features trails at `t_stat = −3.1`. Because `|x|` is symmetric around zero, `f150` has near-zero linear correlation and stays hidden here. [Find the relations a correlation cannot see](#find-the-relations-a-correlation-cannot-see) detects it cleanly.

## Correct the count for rows that resemble their neighbors

When both a feature and the target are persistent (autocorrelated), adjacent rows carry redundant information. Plain `t_stat` uses `n_kish`, which adjusts for unequal weights but assumes rows are independent, so smooth noise produces inflated t-statistics. Across 1,000 *independent* AR(1) pairs (`φ = 0.9` and `0.8`, 3,000 rows each), `|t_stat|` exceeded 1.96 on 45% of pairs. Under `serial_rule="geometric"` at lags 1, 2, 3, 5, 8, and 13, `|t_stat_serial|` exceeded 1.96 on 5.4%—right at the nominal 5% rate.

1. **Supply an increasing list of row lags in `lags`.** Each pair tracks lagged autocorrelations at those lags (counted against `max_state_bytes`).
2. **Set `serial_rule="geometric"`.** The table gains `n_serial`—adjusted via Bartlett's (1935) formula `n_serial = n_kish / (1 + 2 Σ_l ρ_x(l)·ρ_y(l))`—alongside `t_stat_serial`. `"geometric"` fits `ρ(l) = φˡ` per series (reporting `phi_x` and `phi_y`), allowing sparse lags. [`rheon.spec.marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal) documents `"truncated"` and `"bartlett"` for dense lags.
3. **Rank pairs by `|t_stat_serial|` instead of `|t_stat|`.**

This example generates 500 independent AR(1) features (`φ = 0.8`) and an independent AR(1) target (`φ = 0.9`), comparing how often each statistic crosses 1.96:

<details>
<summary>Generate synthetic input data (<code>smooth.parquet</code>)</summary>

```python
import numpy as np
import polars as pl

# Generate 500 independent AR(1) features and an independent AR(1) target (zero true relationship).
rng = np.random.default_rng(5)
n, p = 3_000, 500


# Simulate an AR(1) process: x[i] = phi * x[i - 1] + Gaussian noise.
def ar1(phi, shape):
    e = rng.standard_normal(shape)
    out = np.empty(shape)
    out[0] = e[0]
    for i in range(1, shape[0]):
        out[i] = phi * out[i - 1] + e[i]
    return out


# Write 500 features (phi = 0.8) and target y (phi = 0.9) to Parquet.
columns = [f"f{j}" for j in range(p)]
pl.DataFrame(ar1(0.8, (n, p)), schema=columns).with_columns(y=ar1(0.9, (n,))).write_parquet("smooth.parquet")
```

</details>

```python
import polars as pl
from rheon import polars as rp

# Fit marginal with geometric serial-correlation adjustment across five lags.
columns = [f"f{j}" for j in range(500)]
spec = rp.spec.marginal(
    "smooth", targets=["y"], features=columns, half_life=float("inf"),
    lags=[1, 2, 3, 5, 10],               # 1. row lags for autocorrelation estimation
    serial_rule="geometric",             # 2. emit n_serial and t_stat_serial
)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("smooth.parquet"))
table = bank.marginal("smooth")
# 3. Compare false-positive rates at |t| > 1.96 and effective row counts.
print(f"|t_stat| past 1.96: {(table['t_stat'].abs() > 1.96).mean():.0%}")
print(f"|t_stat_serial| past 1.96: {(table['t_stat_serial'].abs() > 1.96).mean():.0%}")
print(f"n_kish {table['n_kish'][0]:.0f}, n_serial about {table['n_serial'].median():.0f}")
```

```text
|t_stat| past 1.96: 44%
|t_stat_serial| past 1.96: 5%
n_kish 3000, n_serial about 482
```

Unadjusted `t_stat` flags 44% of completely unrelated series, whereas `t_stat_serial` brings the rate down to the nominal 5% by recognizing that 3,000 smooth rows carry roughly 480 independent observations.

## Find the relations a correlation cannot see

Enable streaming bins when a feature may drive a target through a threshold, V-shape, or saturation where linear `corr` is near zero.

1. **Set `bins` (for example `bins=8`).** Each pair tracks target weight, mean, and variance inside each feature bin (`bin_edges`, `bin_n`, `bin_mean_y`, `bin_var_y`). Bin edges are learned once from the first `bin_warm_rows` learned rows—`ceil(125 × bins² / 32)` by default (250 at `bins=8`, 1,000 at `bins=16`)—and stay fixed afterward. Pass `bin_edges` instead of `bins` to supply custom cut points directly.
2. **Compare `split_gain` against `corr²`.** `split_gain` is a single-split regression stump's R²—the fraction of target variance explained by the best cut along the binned profile (with its location in `split_at`). Subtracting `corr²` isolates the nonlinear surplus.
3. **Rank pairs by that surplus (and use `split_gain_t` for ranking only).** Because the cut is picked as the best of `bins − 1` splits, `split_gain_t` overstates significance if interpreted as a p-value.

Binning takes `O(bins)` state per pair and one edge lookup per feature per row, scaling to thousands of columns in the same pass as `corr`. This example re-screens `screen.parquet` from [Rank the pairs](#rank-the-pairs) and ranks features by `split_gain − corr²`:

```python
binned = rp.spec.marginal("binned", targets=["y"], features=features, half_life=float("inf"),
                          bins=8)                                  # 1. track 8-bin target means per pair
bank = rp.ModelBank([binned])
bank.fit(pl.scan_parquet("screen.parquet"))
table = bank.marginal("binned").with_columns(surplus=pl.col("split_gain") - pl.col("corr") ** 2)   # 2. nonlinear surplus over corr²
for r in table.sort("surplus", descending=True).head(3).iter_rows(named=True):              # 3. print top 3 nonlinear pairs
    print(f"{r['feature']}: corr {r['corr']:+.2f}, corr² {r['corr'] ** 2:.3f}, split_gain {r['split_gain']:.3f}")
```

```text
f150: corr +0.02, corr² 0.000, split_gain 0.021
f181: corr +0.00, corr² 0.000, split_gain 0.002
f105: corr +0.01, corr² 0.000, split_gain 0.002
```

`f150` rises straight to first place with ten times the `split_gain` of any noise feature despite its `0.02` linear correlation. For mutual information, rank correlations, or Chatterjee's xi across pairs, see [Measure dependence a correlation misses](measure-dependence-a-correlation-misses.md).

## Keep one spike from drawing a shape

Plain bin means shift by a row's target divided by the bin's row count. A single extreme spike in a sparse bin can therefore distort the binned profile, making a flat residual look strongly nonlinear.

1. **Set `bin_stat="huber"`.** Each bin estimates a one-pass Huber M-location, down-weighting rows far from the current bin location using `bin_huber_delta` (default `1.345`) times the target's robust scale—the same mechanism used by [`huber`](../models/regression.md#huber--robust-regression).
2. **Keep `bin_refit_rows` at its default.** Once `bin_refit_rows` rows (`max(500, 30·bins)`) arrive, the bank refits the buffered initial rows to convergence so early spikes cannot capture the single pass ([The streams one pass leaves captured](../explanation/robust-scale.md#the-streams-one-pass-leaves-captured)). Each group's refit memory reservation returns to `refit_budget` once its refit finishes or when the group closes.
3. **Read `bin_mean_y` and `bin_n` as usual.** Under `"huber"`, `bin_mean_y` holds the robust location while `bin_n` still sums full row weights.

This example injects a single target spike of `1,000` into a thin middle bin holding 20 rows near `0`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Build 20 clean rows near 0 in the middle bin among -5/+5 outer bins, then append one 1,000 spike.
rng = np.random.default_rng(3)
i = np.arange(420)
x = np.where(i % 21 == 0, 0.0, np.where(i % 2 == 0, -0.9, 0.9))
y = np.where(x == 0.0, 0.0, 5.0 * np.sign(x)) + 0.01 * rng.standard_normal(420)
pl.DataFrame({"x": np.append(x, 0.0), "y": np.append(y, 1000.0)}).write_parquet("thin.parquet")

# Compare plain mean vs. Huber location in the middle bin.
for stat in ["mean", "huber"]:
    spec = rp.spec.marginal("m", targets=["y"], features=["x"], half_life=float("inf"),
                            bin_edges=[[-0.5, 0.5]], bin_stat=stat)
    bank = rp.ModelBank([spec])
    bank.fit(pl.scan_parquet("thin.parquet"))
    r = bank.marginal("m").row(0, named=True)
    print(f"{stat}: middle bin {r['bin_mean_y'][1]:.2f} over {r['bin_n'][1]:.0f} rows")
```

```text
mean: middle bin 47.62 over 21 rows
huber: middle bin 0.51 over 21 rows
```

The ordinary mean absorbs one twenty-first of the spike (`47.6`), whereas Huber caps the spike's pull at `0.51` while keeping all 21 rows in `bin_n`. Because 421 rows fall below the default `bin_refit_rows` threshold (`max(500, 30·bins) = 500`), the `0.51` comes purely from the one-pass Huber step.

## Key parameters

Control decay length, serial-correlation adjustments, streaming bins, and outlier-resistant bin summaries with these `marginal` parameters:

| parameter | default | effect |
|---|---|---|
| `half_life` | required (or `lam`) | Exponential decay in rows or clock units (`float("inf")` weights every row equally). |
| `lags` | `None` | Strictly increasing list of positive integer row lags tracked for per-series autocorrelation and lead-lag summaries. |
| `serial_rule` | `None` | Effective-count rule (`"geometric"`, `"truncated"`, or `"bartlett"`) adding `n_serial` and `t_stat_serial`. |
| `bins` / `bin_edges` | `None` | Number of streaming quantile bins (edges fixed after `bin_warm_rows`) or explicit per-feature cut points; adds `split_gain` and `bin_mean_y`. |
| `bin_stat` | `"mean"` | Per-bin location estimator: `"mean"` or robust `"huber"` (using `bin_huber_delta=1.345` and `bin_refit_rows=max(500, 30 × bins)`). |
| `min_weight` | `3.0` | Minimum `weight_sum` before `corr`, `beta`, `t_stat`, and binned split statistics emit non-null values. |

## Check that it worked

**Plant a synthetic feature derived from your target plus noise and verify it tops the ranking.** Add a noisy copy of the target column to your real stream and confirm `marginal` ranks it first with the expected sign.

| what you see | what it means | what to do |
|---|---|---|
| `corr`, `beta`, and `t_stat` null for every pair | the target has not reached `min_weight` (`3` by default, since two rows always correlate at `±1`) | feed more rows |
| many unrelated features show `t_stat` beyond `±2` | serial correlation inflates `n_kish` | set `lags` and `serial_rule`, and rank by `t_stat_serial` |
| `n_serial` and `t_stat_serial` null for a pair | under `"truncated"` or `"bartlett"`, the two series' autocorrelations have opposite signs; under `"geometric"`, fewer than two lags have positive autocorrelation on one side | fall back to `t_stat` for that pair, or switch `serial_rule` |
| bin columns empty and `split_gain` null | fewer than `bin_warm_rows` learned rows have arrived to fix bin edges | feed more rows, or pass explicit `bin_edges` |
| `ValueError` naming `bins` and `window_size` | every [hard window](../GLOSSARY.md#fitting-a-model) snapshot would have to duplicate the full bin histograms | run binned screening in a separate spec without `window_size` |

To measure mutual information, rank correlations, or Chatterjee's xi instead of binned stump gain, switch to `dependence` in [Measure dependence a correlation misses](measure-dependence-a-correlation-misses.md). Once screening narrows the candidate set, fit features jointly with `lasso` or `ewridge` in [Choose columns on the lasso path](choose-columns-on-the-lasso-path.md).

## Next steps

Extend this workflow with these related guides and references:

- [Measure dependence a correlation misses](measure-dependence-a-correlation-misses.md) — rank nonlinear pairs using mutual information, Spearman/Kendall, and Chatterjee's xi with `dependence`.
- [Choose columns on the lasso path](choose-columns-on-the-lasso-path.md) — move from marginal screening to joint penalized feature selection.
- [`marginal` reference](../models/covariance-and-moments.md#marginal--every-pairs-moments-kept-in-the-state) — pair covariance, Bartlett serial correction, and Huber bin equations.
- [Output fields for `marginal`](../OUTPUTS.md#marginal) and [`ModelBank.marginal`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal) — exact per-row and summary table schemas.
