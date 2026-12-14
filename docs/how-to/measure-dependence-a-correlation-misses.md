<!-- kind: how-to -->
# Measure dependence a correlation misses

Detect nonlinear, periodic, or threshold relationships — where Pearson correlation sits near zero — across every `(feature, target)` pair with `dependence`. Compute Miller-Madow mutual information, Spearman's rho, Kendall's tau-b, and Chatterjee's xi online, and track new dependencies that emerge mid-stream.

## Prerequisites

Prepare the environment and inputs before measuring nonlinear dependence:

- rheon installed with Polars, plus NumPy to generate the example Parquet files.
- Numeric features and one or more targets in [clock](../GLOSSARY.md#time) order.
- Familiarity with [`rp.spec.dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) and the formulas in [MODELS.md](../models/covariance-and-moments.md#dependence--nonlinear-dependence-mutual-information-and-rank-correlations).

## Read every pair's dependence

For each `(feature, target)` pair, `dependence` maintains a binned joint histogram for mutual information and a bounded row window for rank statistics. Every emitted measure is computed strictly from rows learned prior to the current row.

1. **Specify `targets` and `features`.** Every feature is paired with every target.
2. **Choose statistics in `measures`.**
   - `"mi_mm"` (the default) computes mutual information in nats with the Miller-Madow upward-bias correction (using Kish's `n_kish` under weights or decay). A negative reading means no dependence was found, because clamping at `0` reintroduces upward bias. `"mi"` gives the uncorrected plug-in value.
   - `"spearman"` and `"kendall"` compute rank correlations — sensitive to monotone curves, blind to symmetric shapes like parabolas.
   - `"xi"` (Chatterjee's xi) approaches `0` under independence and `1` whenever the target is any deterministic function of the feature, monotone or not.
3. **Set `window_rows` or `window_size`.** Rank measures require a window (and cannot combine with finite `half_life`), and a window lets mutual information adapt to shifting relations. For mutual information alone, omitting the window runs over all history or with exponential decay via `half_life`.
4. **Leave `bins` unset at first.** rheon chooses the largest bin count up to `16` that averages at least five rows per joint cell. Early rows are withheld with `withheld_reason` `"below_warm_rows"` while column bin edges are learned.
5. **Run the query, or fit a bank and call `bank.dependence(spec)`** for a compact one-row-per-pair summary (grown tables and window buffers count toward `bank.total_bytes()`).

This example combines linear, parabolic, sinusoidal, and pure-noise features against one target and evaluates the trailing 2,000 rows beside Pearson correlation:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Build y from linear, parabolic, and sinusoidal terms plus an unrelated noise column.
rng = np.random.default_rng(51)
n = 10_000
f = {name: rng.uniform(-2, 2, n) for name in ("linear", "parabola", "cycle", "noise")}
y = 0.5 * f["linear"] + f["parabola"] ** 2 + np.sin(3 * f["cycle"]) + rng.normal(0, 0.5, n)
pl.DataFrame({**f, "y": y}).write_parquet("pairs.parquet")

# 1 to 4. Fit mutual information, Spearman's rho, and Chatterjee's xi over a 2,000-row window.
spec = rp.spec.dependence("dep", targets=["y"], features=list(f), measures=["mi_mm", "spearman", "xi"], window_rows=2_000)
bank = rp.ModelBank([spec])
bank.fit(pl.scan_parquet("pairs.parquet"))

# 5. Print one row per pair alongside the trailing 2,000-row Pearson correlation.
pearson = {k: float(np.corrcoef(v[-2_000:], y[-2_000:])[0, 1]) for k, v in f.items()}
print(bank.dependence("dep").select("feature", "mi_mm", "spearman", "xi").with_columns(pearson=pl.col("feature").replace_strict(pearson)))
```

```text
shape: (4, 5)
┌──────────┬──────────┬───────────┬───────────┬───────────┐
│ feature  ┆ mi_mm    ┆ spearman  ┆ xi        ┆ pearson   │
│ ---      ┆ ---      ┆ ---       ┆ ---       ┆ ---       │
│ str      ┆ f64      ┆ f64       ┆ f64       ┆ f64       │
╞══════════╪══════════╪═══════════╪═══════════╪═══════════╡
│ linear   ┆ 0.092642 ┆ 0.382773  ┆ 0.087795  ┆ 0.38556   │
│ parabola ┆ 0.388381 ┆ 0.010946  ┆ 0.338843  ┆ 0.023279  │
│ cycle    ┆ 0.126776 ┆ -0.192049 ┆ 0.129578  ┆ -0.19537  │
│ noise    ┆ 0.004835 ┆ -0.003932 ┆ -0.009902 ┆ -0.005169 │
└──────────┴──────────┴───────────┴───────────┴───────────┘
```

`parabola` dominates the target's variance, yet both Pearson and Spearman put it near zero alongside `noise`. Both `mi_mm` and `xi` rank `parabola` first while keeping `noise` near `0`.

## Follow a dependence that appears

Without a window, column bin edges are learned once during warm-up and never move. If a column subsequently shifts outside its initial range, values pile into the outer bin and mutual information stays muted despite strong dependence. Pairing a window with a rank measure re-learns bin edges from the live window as ranks refresh, tracking sudden regime changes cleanly.

1. **Combine `window_rows` (or `window_size`) with `"mi_mm"` and a rank measure** such as `"xi"`.
2. **Read the per-row fields (`<measure>_<feature>_<target>`)** to watch the dependence turn on.

This example switches `y` from pure noise to `x²` at row 5,000, comparing a 1,000-row window against full-history mutual information:

```python
# Switch y from pure noise to x^2 + noise starting at row 5,000.
rng = np.random.default_rng(52)
x = rng.uniform(-2, 2, n)
y = np.where(np.arange(n) >= 5_000, x ** 2, 0.0) + rng.normal(0, 0.5, n)
pl.DataFrame({"x": x, "y": y}).write_parquet("onset.parquet")

# 1. Compare a 1,000-row window (mi_mm + xi) against unwindowed full-history mi.
specs = [
    rp.spec.dependence("window", targets=["y"], features=["x"], measures=["mi_mm", "xi"], window_rows=1_000),
    rp.spec.dependence("all_rows", targets=["y"], features=["x"], measures=["mi"]),
]
out = pl.scan_parquet("onset.parquet").rheon.fit_predict(specs).collect().with_row_index("row")

# 2. Inspect both specs on five rows around the onset.
print(out.filter(pl.col("row").is_in([4_999, 5_250, 5_500, 6_000, 9_999])).select("row", pl.col("window").struct.field("mi_mm_x_y", "xi_x_y"), all_rows_mi=pl.col("all_rows").struct.field("mi_x_y")))
```

```text
shape: (5, 4)
┌──────┬───────────┬──────────┬─────────────┐
│ row  ┆ mi_mm_x_y ┆ xi_x_y   ┆ all_rows_mi │
│ ---  ┆ ---       ┆ ---      ┆ ---         │
│ u32  ┆ f64       ┆ f64      ┆ f64         │
╞══════╪═══════════╪══════════╪═════════════╡
│ 4999 ┆ -0.008167 ┆ 0.01302  ┆ 0.021875    │
│ 5250 ┆ 0.095288  ┆ 0.02058  ┆ 0.022643    │
│ 5500 ┆ 0.254249  ┆ 0.123585 ┆ 0.024583    │
│ 6000 ┆ 0.799878  ┆ 0.60358  ┆ 0.032447    │
│ 9999 ┆ 0.804966  ┆ 0.597787 ┆ 0.095515    │
└──────┴───────────┴──────────┴─────────────┘
```

Once 1,000 post-onset rows fill the window (row 6,000), `mi_mm_x_y` reaches `0.80` and `xi_x_y` reaches `0.60`. Unwindowed `all_rows_mi` reaches only `0.1` by row 9,999 because its initial `y` bin edges were calibrated on noise around `0` and `x²` runs past them.

## Key parameters

Select dependence statistics, hard-window scope, binning behavior, and rank refresh cadence with these core `dependence` parameters:

| parameter | default | effect |
|---|---|---|
| `measures` | `["mi_mm"]` | Subset of `"mi_mm"` (bias-corrected, unclamped below `0`), `"mi"` (plug-in), `"spearman"`, `"kendall"`, and `"xi"`. |
| `window_rows` | `None` | Exact positive-weight row count kept for rank measures and adaptive bin edges. |
| `window_size` | `None` | Clock-unit hard window alternative to `window_rows` (refused beside finite `half_life`). |
| `bins` | auto (up to `16`) | Number of bins per column (`2` to `65,534`) used by `"mi"` and `"mi_mm"`. |
| `bin_rule` | `"quantile"` | Edge placement strategy learned during warm-up: `"quantile"` (equal-weight) or `"fixed"` (equal-width). |
| `rank_every` / `rank_every_rows` | `None` / `1` | Refresh cadence for per-row `"spearman"` and `"xi"` updates (`bank.dependence()` always computes exact values). |

## Check the result

**Include an independent noise column beside your real features** (like `noise` in the first recipe) to establish a practical zero floor. Plug-in mutual information carries an upward finite-sample bias near `(bins - 1)² / (2 N)`. Using `"mi_mm"` subtracts most of that bias.

| what you see | what it means | what to do |
|---|---|---|
| all measures null on early rows (`below_warm_rows` or `below_min_weight`) | bin edges are still being learned, or a clock window has not reached `min_weight` | wait past warm-up, or adjust `bins` / `bin_warm_rows` |
| error stating a rank measure needs a window | `"spearman"`, `"kendall"`, and `"xi"` compute over buffered window rows | pass `window_rows` or `window_size` (without finite `half_life`) |
| mutual information well above `0` on pure noise | plug-in bias from using too many bins for the sample size | switch to `"mi_mm"`, or reduce `bins` |
| mutual information stays flat after a strong relation appears | values drifted past the initial warm-up bin edges | add a window with a rank measure, or set fixed `bin_edges` spanning the full range |
| a column's measures remain null permanently (`not_identified`) | the column was constant when bin edges were learned | inspect the input ([Check a stream's data quality](check-data-quality.md)) |

For fast linear screening and binned regression stumps across thousands of features, switch to `marginal` in [Screen features against a target](screen-features-against-a-target.md). To track exponentially weighted covariance and partial correlations across feature pairs without a target, use `ew_cov` in [Track the average correlation](track-the-average-correlation.md).

## Next steps

Extend this workflow with related guides and references:

- [`dependence` in MODELS.md](../models/covariance-and-moments.md#dependence--nonlinear-dependence-mutual-information-and-rank-correlations) — estimator formulas, Miller-Madow correction, and memory sizing.
- [`dependence` in OUTPUTS.md](../OUTPUTS.md#dependence) — exact per-row output fields and summary columns from `bank.dependence()`.
- [Screen features against a target](screen-features-against-a-target.md) — screen thousands of features linearly and with binned stumps using `marginal`.
- [Fit a nonlinear relation with kernel ridge](fit-a-nonlinear-relation-with-kernel-ridge.md) — model nonlinear relationships discovered by `mi_mm` or `xi`.
