<!-- kind: reference -->
# Data quality

This reference lists every finding that `bank.check()` reports, along with its threshold, its impact on a fit, and how to fix it. `bank.check()` inspects statistics the bank already maintains during a pass, while an `audit` spec tracks column properties that models do not keep. Every problem listed here is fixed with Polars expressions in the query before the bank.

Where [Diagnostics](DIAGNOSTICS.md) asks whether a model is performing well, this reference asks whether the input data can support a reliable fit at all.

For a step-by-step walkthrough of adding an `audit` spec, reading findings, and cleaning the input query, see [Check a stream's data quality](how-to/check-data-quality.md). For the underlying math and why these checks add zero overhead to model runs, see [How the data quality checks work](explanation/how-data-quality-checks-work.md).

Key terms used across `check()` findings:

| term | meaning |
|---|---|
| spec | the definition of one model: its model family, input columns, and time policy, built with helpers like `rheon.spec.ewridge(...)` ([all models](MODELS.md#the-models-at-a-glance)) |
| bank | `rp.ModelBank`: a collection of models (one per spec and group) fitted together over the same rows; `bank.fit(lf)` learns from a query, while `bank.fit_predict_batches(lf)` also yields each row's out-of-sample prediction |
| pass | one streaming traversal of a bank over its input |
| audit | `rheon.spec.audit`: a read-only spec that learns no model and records per-column data-quality statistics |
| usable value | a finite value within the accepted numeric range: not null, NaN, or ±inf, with magnitude at most `1e100` (and for nonzero weights, at least `1e-100`) |
| group | a subset of rows sharing one value of the spec's `group` column, each fitted with its own independent model |
| `half_life`, `gap_cap` | `half_life` is the clock distance over which a learned row's weight halves; `gap_cap` caps the maximum single-step clock decay |
| Gram | the running co-moment matrix maintained by `ewridge`, `lasso`, and `ew_cov` to solve fits |
| Kish rows | `weight_sum² / Σw²`: the effective number of equally weighted rows represented by a set of decayed weights |
| robust z | distance from the median measured in scaled median absolute deviations (`1.4826 × MAD`) |

Use this index to look up any finding code or see whether detecting a problem requires an `audit` spec:

| problem | finding codes | needs `audit`? |
|---|---|---|
| [How the checks work](#how-the-checks-work) | [`not_checked`](#not_checked) | no |
| [Null values](#null-values) | [`missing`](#missing), [`few_learned`](#few_learned), [`nothing_learned`](#nothing_learned) | optional (models report roles; `audit` reports raw columns) |
| [Sentinel values](#sentinel-values) | [`sentinel`](#sentinel), [`past_limit`](#past_limit) | `sentinel` only |
| [Censored and bracketed targets](#censored-and-bracketed-targets) | [`crossed_bracket`](#crossed_bracket), [`row_kinds`](#row_kinds) | no |
| [Constant and frozen features](#constant-and-frozen-features) | [`constant`](#constant), [`frozen`](#frozen), [`low_support`](#low_support), [`solve_failures`](#solve_failures) | `frozen` only |
| [A level far above its spread, and scales apart](#a-level-far-above-its-spread-and-scales-apart) | [`level_over_spread`](#level_over_spread), [`scales_apart`](#scales_apart), [`ridge_shrinks`](#ridge_shrinks) | no |
| [Duplicated and collinear features](#duplicated-and-collinear-features) | [`duplicate`](#duplicate), [`collinear`](#collinear) | `duplicate` only (`pairs=True`) |
| [Categories stored as numbers](#categories-stored-as-numbers) | [`few_values`](#few_values) | yes |
| [Random walks](#random-walks) | [`random_walk`](#random_walk) | yes |
| [Heavy tails](#heavy-tails) | [`heavy_tails`](#heavy_tails) | yes |
| [One value that holds most of the spread](#one-value-that-holds-most-of-the-spread) | [`dominant_value`](#dominant_value) | no |
| [Leakage](#leakage) | [`leakage`](#leakage) | no |
| [The clock](#the-clock) | [`step_back`](#step_back), [`resets`](#resets), [`duplicate_stamps`](#duplicate_stamps), [`gaps`](#gaps), [`irregular_clock`](#irregular_clock) | `duplicate_stamps`, `gaps`, `irregular_clock` |
| [Too little data for the fit](#too-little-data-for-the-fit) | [`few_rows`](#few_rows), [`group_sizes`](#group_sizes), [`never_settled`](#never_settled), [`below_min_weight`](#below_min_weight), [`withheld`](#withheld) | no |

## How the checks work

**`check()` inspects only state the bank already keeps; add an `audit` spec to check raw column behavior.** Without an `audit` spec in the bank, `check()` cannot detect sentinels, frozen feeds, discrete codes, random walks, heavy tails, duplicate columns, or irregular clock spacing. Because groups closed under `group_close` are freed from the bank, `check()` inspects only open groups, and `audit` refuses `group_close`. See [What the check reads](explanation/how-data-quality-checks-work.md#what-the-check-reads) for why model-side checks add no runtime cost.

**Every finding carries one of three severities:**

- **`error`:** the model cannot learn meaningful parameters (for example, a constant target or zero learned rows).
- **`warning`:** the model fits, but its estimates or predictions are likely degraded or unreliable.
- **`info`:** notable data structure that may be intentional (for example, a sparse target present on one-third of rows).

<a id="not_checked"></a>

**`not_checked` (`info`) indicates that NumPy is not installed.** The Gram-based `collinear` and `leakage` checks depend on the optional NumPy extra. Install it with `pip install "rheon[polars,numpy]"`.

**Every detection threshold was calibrated empirically for both sensitivity and zero false alarms on clean data.** Calibration used seeded streams (2,000 rows unless noted) across ten random seeds. Fifteen specs — covering every model family `check()` inspects — ran across the first five clean shapes (750 runs total) with zero `error` or `warning` findings. An `audit` spec ran across all twelve clean shapes with zero `error` or `warning` findings as well, emitting only a single `info` finding for the target missing on 60% of rows. Every planted defect in those same streams was caught on all ten seeds for every affected spec and for no unaffected spec. Each problem's own calibration numbers appear under its heading, and `tests/test_check.py` verifies the full benchmark matrix:

| clean stream shape | checked by |
|---|---|
| three independent features, R² = 0.9 | all 15 specs and `audit` |
| ten features correlated at 0.8, R² = 0.99 (correlated, not collinear) | all 15 specs and `audit` |
| five groups of 400 rows, R² = 0.5, `half_life=50` | all 15 specs and `audit` |
| forty groups of 50 rows, `half_life=5` (verifies small-sample noise guards) | all 15 specs and `audit` |
| target present on 40% of rows (sparse target) | all 15 specs and `audit` |
| persistent columns with lag-1 autocorrelation 0.9 and 0.95 | `audit` |
| uniform random values | `audit` |
| Poisson counts centered near 50 | `audit` |
| continuous values rounded to two decimals around 100 | `audit` |
| clock with uniform step sizes in `[0.5, 1.5]` | `audit` |
| six coarse-grid columns over 10,000 rows: hour-of-day on minute data, regime staying put with probability 0.99, price in ticks, spread in whole ticks, integer-rounded AR(0.9), and whole-degree temperature | `audit` |

See the [`ModelBank.check` docstring](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check) for the complete list of codes and exact thresholds.

**About the recipes on this page.** Each recipe plants one defect into synthetic data, writes it to Parquet, and scans it lazily with `pl.scan_parquet`, matching production streaming usage. Shown outputs omit warnings printed to stderr (such as `ReadinessWarning`). Any printed number exceeding one million indicates a blown-up fit whose trailing digits depend on platform floating-point rounding.

## Null values

<a id="missing"></a>
<a id="few_learned"></a>
<a id="nothing_learned"></a>

**A model skips any row where a feature or weight is missing.** Nulls, NaN, ±inf, magnitudes above `1e100`, and nonzero weights below `1e-100` in magnitude all count as missing. On a skipped row, every output field is null, nothing is learned, and the clock does not advance — the next learned row measures its clock step from the previous non-skipped row. Because `ewridge`, `lasso`, and `ew_cov` keep a joint Gram matrix across all columns, one missing feature drops the entire row for every column. If one feature is missing on 30% of rows, 30% of rows are lost across the whole model; with 1,000 features, a null in any single column drops the row.

<a id="the-range-of-numbers"></a>

**Accepted numeric ranges.** rheon validates numeric inputs against explicit bounds so internal sums stay finite and well-scaled:

| column role | accepted range | behavior outside range |
|---|---|---|
| feature, target | finite, magnitude at most `1e100` | treated as missing: a missing feature skips the row; a missing target still predicts and advances the clock without learning that target |
| weight | exactly `0`, or magnitude between `1e-100` and `1e100` | treated as missing and skips the row (`1e-200` is skipped just like `1e200`, never treated as weight `0`; negative weights below `1e-100` in magnitude are also missing, whereas negative weights in `[-1e100, -1e-100]` are refused as negative) |
| float clock (`clock`, `label_clock`, and `rp.stream` clocks) | finite, magnitude at most `1e100` | refused row by row (just like a null, NaN, or infinite clock); an out-of-range `label_clock` value never arrives (just like null or NaN) |

These limits keep every intermediate sum representable in IEEE-754 double precision: squares of values or weights stay within `1e200` and `1e-200`, and products of weights with squared values fit inside `1e300`. Below roughly `1e-162`, a weight's square underflows to `0`, which breaks Kish row counts, robust standard errors, and hard-window variances by treating the row as having zero weight. Likewise, two float clocks more than `8e307` apart can overflow double-precision subtraction when computing a window span, breaking window eviction.

In `cross_*` and `ewm_profile`, out-of-range weights behave as weight `0`; in `rp.eval`, weighted metrics omit those rows. A weight between `0` and `1e-100` does not mean "learn slightly". Rescale the weight column by a common constant (scaling `min_weight` to match), or set near-zero weights explicitly to `0` to predict without learning. For float clocks exceeding `1e100`, subtract an origin or rescale before passing the stream to the bank.

| code | severity | fires when |
|---|---|---|
| `missing` | warning (error at 100%) | a feature or weight is missing on 10% or more of fed rows |
| `missing` | info | a target is missing on 50% or more of rows (normal for sparse targets; investigate if unexpected after a join) |
| `missing` (from `audit`) | info (error at 100%) | any audited column is missing on 10% or more of rows (`audit` does not distinguish features from targets) |
| `few_learned` | warning | fewer than half of fed rows were processed due to missing features or weights; names the most frequently missing column |
| `nothing_learned` | error | a model (one spec on one group) received rows but learned from none |

**Leave feature gaps as nulls whenever missingness does not depend on the target — filling with a running mean or forward fill biases slopes.** See [When skipping a row is safe](explanation/how-data-quality-checks-work.md#nulls-when-skipping-a-row-is-safe) for why skipping beats imputation and why rheon does not build pairwise Grams across different row subsets.

This recipe plants gaps in `x1` on more than half of the rows in two ways: completely at random, and preferentially when `y` is high. It then compares leaving gaps alone, running-mean fill, forward fill, and dropping `x1`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = 1.0 * x0 + 0.5 * x1 + noise with corr(x0, x1) = 0.6.
# Build two gappy copies of x1: one missing at random, one missing when y is high.
rng = np.random.default_rng(7)
n = 20_000
x0 = rng.standard_normal(n)
x1 = 0.6 * x0 + 0.8 * rng.standard_normal(n)
y = 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)
# Draw missingness masks for both mechanisms.
gap_at_random = rng.random(n) < 0.6
gap_when_y_high = rng.random(n) < 1 / (1 + np.exp(-2 * y))
pl.DataFrame(
    {
        "x0": x0,
        "y": y,
        "x1_random": np.where(gap_at_random, np.nan, x1),
        "x1_by_y": np.where(gap_when_y_high, np.nan, x1),
    }
).fill_nan(None).write_parquet("gaps.parquet")
lf = pl.scan_parquet("gaps.parquet")


# Helper: fit an un-decayed least-squares regression over a query.
def slopes(query, features):
    """Fit plain least squares (no decay) over the query; return the bank and the coefficients."""
    spec = rp.spec.ewridge("ols", targets=["y"], features=features, half_life=float("inf"))
    bank = rp.ModelBank([spec])
    bank.fit(query)
    return bank, dict(bank.coef().select("term", "coef").iter_rows())


# Inspect check() findings on the random-gap feature.
bank, _ = slopes(lf, ["x0", "x1_random"])
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)

# Compare recovered slopes for x0 and x1 (true: 1.00, 0.50) across four gap-handling strategies.
print(f"{'gaps':10} {'left alone':>12} {'mean fill':>12} {'forward fill':>12} {'drop x1':>12}")
for x1 in ["x1_random", "x1_by_y"]:
    running_mean = pl.col(x1).cum_sum().forward_fill() / pl.col(x1).cum_count()
    ways = [
        lf,  # leave nulls alone so the bank skips gappy rows
        lf.with_columns(pl.col(x1).fill_null(running_mean)),  # impute with running mean
        lf.with_columns(pl.col(x1).fill_null(strategy="forward")),  # carry last observation forward
    ]
    # Collect slopes for each fill strategy, then for dropping x1 altogether.
    cells = []
    for query in ways:
        b = slopes(query, ["x0", x1])[1]
        cells.append(f"{b['x0']:.2f} {b[x1]:.2f}")
    cells.append(f"{slopes(lf, ['x0'])[1]['x0']:.2f} -")
    print(f"{x1:10} " + " ".join(f"{c:>12}" for c in cells))
```

```text
warning few_learned ols x1_random 0.398
warning missing ols x1_random 0.602
gaps         left alone    mean fill forward fill      drop x1
x1_random     0.99 0.51    1.21 0.37    1.26 0.15       1.30 -
x1_by_y       0.73 0.37    1.28 0.13    1.29 0.07       1.30 -
```

`check()` flags `x1_random` as missing on 60% of rows, leaving the model to learn from 40% of them. Under random gaps, leaving nulls alone recovers unbiased slopes (`0.99` and `0.51` versus the true `1.00` and `0.50`) at the cost of fewer rows. Every alternative biases both coefficients. Running-mean fill pulls `x1`'s slope down to `0.37` and pushes `x0` up to `1.21`; forward fill collapses `x1` to `0.15`. Dropping `x1` leaves `x0` at `1.30`, absorbing `0.6 × 0.5` of `x1`'s effect. When missingness depends on `y`, every strategy is biased, yet leaving gaps as nulls remains the least distorted.

**What to do.** Leave feature gaps as nulls so the model skips those rows unless missingness depends on the target. If a feature drops most rows while adding little predictive power, remove it from the spec after checking that it is not strongly correlated with kept features. For intentionally sparse targets (`missing` at `info`), configure `target_gaps` on `ewridge` or `lasso` to control how missing targets affect decay and learning.

## Sentinel values

<a id="sentinel"></a>

**Models treat any finite sentinel value inside `1e100` — such as `-999` or `0` standing for "not measured" — as a real observation.** NaN, ±inf, and magnitudes above `1e100` are automatically skipped (so `1e308` never reaches a model), whereas in-range sentinels act as massive planted outliers that pull least-squares fits off course.

| code | severity | fires when |
|---|---|---|
| `sentinel` | warning | a column contains `+inf`, `-inf`, or a magnitude above `1e100` (each row is skipped like null — often a division by zero or a sentinel like `1e308`) |
| `sentinel` | info | a column contains `NaN` rather than null (models skip `NaN`, whereas Polars' `fill_null`, `drop_nulls`, and `null_count` ignore `NaN`) |
| `sentinel` | warning | a single value accounts for at least 1% of usable rows and occurs at least 5 times as often as the upper bound for any other value (columns with 10 or fewer distinct values and frozen columns are excluded) |

These thresholds were calibrated empirically across ten seeds. Planting `-999` on 5% of a continuous column produced observed shares of 3.9% to 5.8%, at 9.8 to 12 times the next value's upper bound. A 3% sentinel was detected on 10 of 10 seeds; a 2% sentinel fired on 1 seed at the default cap and on all 10 seeds with `distinct_cap=1024`. By contrast, clean Poisson counts centered around 50 (whose mode spans 6% of rows) stayed at or below 1.23 times the next value.

See [A sentinel erases a slope](explanation/how-data-quality-checks-work.md#a-sentinel-erases-a-slope) for the math behind why a 5% sentinel collapses a slope to zero.

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate a feed that encodes missing x1 values as -999 on 5% of rows.
rng = np.random.default_rng(11)
n = 20_000
x0 = rng.standard_normal(n)
x1 = rng.standard_normal(n)
y = 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)
x1_fed = np.where(rng.random(n) < 0.05, -999.0, x1)
pl.DataFrame({"x0": x0, "x1": x1_fed, "y": y}).write_parquet("sentinel.parquet")
lf = pl.scan_parquet("sentinel.parquet")


# Helper: run an audit and ridge regression, returning the bank, final slopes, and R².
def run(query):
    """Fit an audit and a ridge regression; return the bank, the final coefficients and R²."""
    audit = rp.spec.audit("audit", columns=["x0", "x1", "y"])
    model = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=2_000.0)
    bank = rp.ModelBank([audit, model])
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=5_000)).unnest("ridge").tail(10_000)
    r2 = out.select(1 - (pl.col("y") - pl.col("pred_y")).pow(2).mean() / pl.col("y").var()).item()
    return bank, dict(bank.coef().select("term", "coef").iter_rows()), r2


# 1. Fit on the raw feed and print audit findings, slopes, and R².
bank, coef, r2 = run(lf)
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)
print(f"left alone:     x0 {coef['x0']:.2f}, x1 {coef['x1']:.3f}, R² {r2:.3f}")

# 2. Replace -999 with null so the model skips affected rows cleanly.
fixed = lf.with_columns(
    pl.when(pl.col("x1") == -999).then(None).otherwise(pl.col("x1")).alias("x1")
)
bank, coef, r2 = run(fixed)
print(f"-999 made null: x0 {coef['x0']:.2f}, x1 {coef['x1']:.3f}, R² {r2:.3f}")
print(f"findings after the fix: {bank.check().height}")
```

```text
warning sentinel audit x1 0.0461
info heavy_tails audit x1 937.0
left alone:     x0 1.01, x1 0.000, R² 0.442
-999 made null: x0 1.00, x1 0.480, R² 0.549
findings after the fix: 0
```

The audit detects `-999` on 4.6% of usable rows in `x1`, along with the resulting extreme tail (`937` robust standard deviations from the median). The ridge spec emits no warning of its own because `-999` is a valid finite float. Left untouched, `x1`'s slope collapses to `0.000` (versus the true `0.5`) and out-of-sample R² over the final 10,000 rows drops to `0.442`. Converting `-999` to null lets the bank skip those 5% of rows cleanly, restoring the slope to `0.480` and R² to `0.549` (near the theoretical ceiling of `0.556`). Because the skipped rows occur at random, the estimated slopes remain unbiased ([Null values](#null-values)).

<a id="past_limit"></a>

A censored regression meets the same trap from the other side. `tobit` reads a target at or past its limit as censored there. A target that runs strictly past a fixed `left` or `right`, as one that goes negative under the default left limit of 0, has each such row cut to the limit, its own value lost, without an error.

| code | severity | fires when |
|---|---|---|
| `past_limit` | warning | a `tobit` target's smallest value lies strictly below its fixed `left`, or its largest strictly above its fixed `right` (a value at the limit is the censored row the model expects; limits read from a column are not checked); for a bracket, its `upper_bound` column below `left` or its `lower_bound` column above `right`, a bracket wholly past the limit |

**What to do.** Map sentinels to null before the bank using `pl.when(pl.col("x1") == -999).then(None).otherwise(pl.col("x1"))`, and normalize `NaN` with `pl.col("x1").fill_nan(None)` so Polars' null operations handle them consistently. If a frequent repeated value is genuine (such as a rate that legitimately sits at zero), keep it and consider adding a binary indicator column for that regime.

## Censored and bracketed targets

<a id="crossed_bracket"></a>
<a id="row_kinds"></a>

`tobit` reads each row of a target as one of four kinds: exact, at or past its lower limit, at or past its upper one, or, for a bracket (`rp.target(lower_bound=..., upper_bound=..., name=...)`), between the bracket's two ends. A bracket open on one side is the second or third kind: at or below its upper end (or the lower limit), or at or above its lower end (or the upper limit). A bracket's `lower_bound` and `upper_bound` columns are listed by `describe()` under roles of their own: an end is null wherever the bracket is open on that side, so the null and constant checks of a target do not apply to them. A bracket whose lower end is above its upper end says the value lies in an empty set, so the row teaches nothing.

| code | severity | fires when |
|---|---|---|
| `crossed_bracket` | warning | a bracket's `lower_bound` is above its `upper_bound` on any row (two swapped columns are the usual cause) |
| `row_kinds` | info | always for `tobit`: the share of the rows read for each target that were exact, at each limit, and between a bracket's ends |

**What to do.** Swap the two columns of a crossed bracket, or null its ends on rows whose record is not to be trusted.

## Constant and frozen features

<a id="constant"></a>
<a id="frozen"></a>
<a id="low_support"></a>
<a id="solve_failures"></a>

**A constant feature is collinear with the intercept, and a frozen feed creates the same degeneracy over a stalled stretch.** A column equal to `c` on every row is `c` times the intercept column, so the data cannot separate its slope from the intercept. Models with a persistent ridge (`ewridge`) pin that slope through regularization and continue predicting reliably, and `rls` at its default holds the slope where it is, at 0 for a feature that never moved. `rls` with a prior (`delta` above 0), which decays away, loses identifiability and winds up. A forward-filled feed that stalls reproduces this problem over time.

| code | severity | fires when |
|---|---|---|
| `constant` | error | a target takes a single value on every row (nothing to learn) |
| `constant` | warning | a feature or audited column takes a single value on every row |
| `frozen` | warning | (from `audit`) consecutive identical rows, minus repeats expected by chance from value frequencies, exceed smallest-step moves by at least 5 standard errors in a column whose smallest step accounts for less than half its moves |
| `low_support` | warning | more than half of the weakest coefficient comes from ridge regularization rather than data (omitted when the column is already flagged as `constant`, `collinear`, or `ridge_shrinks`) |
| `solve_failures` | warning | a solve met a singular system, and was made with a small share added to its diagonal or failed and retained the previous fit (typically constant/collinear features or too few rows); for `lasso` (`info`), coordinate descent hit its iteration cap on more than 5% of solves (excluding initial underdetermined Grams, verified at a 5% binomial tail), signaling features that repeat one another, or more nonzero slopes than effective rows |

**How `frozen` distinguishes a stalled feed from discrete values.** A smoothly varying series at finite precision repeats its previous value roughly half as often as it moves by its smallest nonzero step. Zero change is just one step on that quantization grid, whereas a stalled feed injects extra zero changes (an atom at zero). For each column, `audit` tracks the smallest nonzero increment, the moves at that increment (`at_step`), and consecutive repeats (`repeats`). It subtracts repeats expected purely from value frequencies (for instance, a sentinel on 20% of rows repeats on 4% of consecutive pairs by chance). `frozen` fires whenever excess repeats outnumber smallest-step moves by 5 standard errors: `(repeats − chance − at_step) / sqrt(repeats + at_step) ≥ 5`.

**`frozen` intentionally skips coarse-grid columns, even if they stall.** Coarse-grid columns are those where the smallest nonzero increment makes up half or more of all moves — such as hour-of-day on minute bars, persistent regimes, tick-level prices, whole-tick spreads, counts, or integer temperatures. Because long flat stretches are normal there, no atom at zero can be separated. Likewise, `frozen` cannot tell a stalled feed from a series alternating between long pauses and fine moves. A synthetic price moving by 0.1 ticks per row for 200 rows and 3 ticks per row for the next 200 flagged as frozen on 10 of 10 seeds.

Empirical calibration across ten seeds confirmed the following detection rates:

| planted stall | `frozen` test statistic |
|---|---:|
| feed stalled for the final 10% of rows | 12.6 or higher |
| forward-filled every 2, 3, 5, or 10 rows | 31.6 or higher |
| 50 consecutive stuck rows in mid-stream | 6.7 |
| 30 consecutive stuck rows in mid-stream | 5.1 |

A 25-row stall stayed below threshold. Clean continuous columns stayed at or below `0.6` (even when rounded to two decimals), and all six coarse-grid columns from [How the checks work](#how-the-checks-work) remained silent.

See [A frozen feature winds up `rls`](explanation/how-data-quality-checks-work.md#a-frozen-feature-winds-up-rls) for why a decaying prior causes `rls` slopes to explode during a freeze.

This recipe freezes `x1` from row 300 to row 3,300 (150 half-lives at `half_life=20`) while forward-filling its last observed value and recording observation timestamps in `x1_seen`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Freeze x1 from row 300 to row 3,300 via forward fill while recording its observation clock in x1_seen.
rng = np.random.default_rng(3)
n = 3_500
t = np.arange(n, dtype=float)
x0 = rng.standard_normal(n)
x1 = rng.standard_normal(n)
y = 1.0 * x0 + 0.5 * x1 + 0.2 * rng.standard_normal(n)
# Mask the stalled interval and materialize the forward-filled feed.
stopped = (t >= 300) & (t < 3_300)
pl.DataFrame(
    {
        "t": t,
        "x0": x0,
        "x1": np.where(stopped, x1[299], x1),
        "x1_seen": np.where(stopped, 299.0, t),
        "y": y,
    }
).write_parquet("frozen.parquet")
lf = pl.scan_parquet("frozen.parquet")


# Helper: fit an audit and model, measuring peak |slope| during the stall and post-recovery RMSE.
def run(query, model):
    """Fit an audit and the model; print the findings once. Return x1's largest |slope| while it
    was held, and the rms error of the predictions after it moves again."""
    bank = rp.ModelBank(
        [rp.spec.audit("audit", columns=["x0", "x1"], clock="t", gap_cap=5.0), model]
    )
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=1_000)).unnest(model["name"])
    # Measure coefficient blow-up during the stall and prediction error once x1 resumes.
    held = out.filter((pl.col("t") >= 300) & (pl.col("t") < 3_300))
    slope = held.select(pl.col("coef").list.get(2).abs().max()).item()  # coef: [intercept, x0, x1]
    moved = out.filter(pl.col("t") >= 3_300)
    rmse = moved.select((pl.col("pred_y") - pl.col("y")).pow(2).mean().sqrt()).item()
    return bank, slope, rmse


# 1. Run rls on the forward-filled feed and print check() findings.
common = dict(
    targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=20.0, coef_every=1
)
rls = rp.spec.rls("rls", delta=1.0, **common)
bank, slope, rmse = run(lf, rls)
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)
print(f"rls, left alone:      largest |slope| while held {slope:.2g}, rms error after {rmse:.2g}")

# 2. Null out values older than 1 row so rls skips stale observations.
stale = pl.col("t") - pl.col("x1_seen") > 1
fixed = lf.with_columns(pl.when(stale).then(None).otherwise(pl.col("x1")).alias("x1"))
bank, slope, rmse = run(fixed, rls)
print(f"rls, stale rows null: largest |slope| while held {slope:.3g}, rms error after {rmse:.3g}")

# 3. Compare with ewridge on the raw feed (its ridge regularization never decays away).
bank, slope, rmse = run(lf, rp.spec.ewridge("ewridge", **common))
print(f"ewridge, left alone:  largest |slope| while held {slope:.3g}, rms error after {rmse:.3g}")
```

```text
warning frozen audit x1 7.79
info heavy_tails audit x1 16.4
rls, left alone:      largest |slope| while held 5.4e+13, rms error after 3.7e+12
rls, stale rows null: largest |slope| while held 0.481, rms error after 0.234
ewridge, left alone:  largest |slope| while held 0.481, rms error after 0.247
```

The audit catches `x1` repeating on 86% of rows (`7.79` standard errors above its smallest-step baseline). Because most entries share one value, `x1`'s robust spread is zero and its robust z is undefined (`None`), so `heavy_tails` triggers on excess kurtosis (`16.4`) instead. On the raw feed, the slope of `rls` with a prior of `delta=1` on `x1` (true value `0.5`) drifts past `1e13` during the freeze, exploding post-recovery RMSE into the trillions. Nulling stale rows lets `rls` skip the outage cleanly. `gap_cap` caps the single recovery step at 5 rows of decay, keeping the slope at `0.481` and post-recovery RMSE at `0.234` (near the `0.2` noise floor). Even on the raw frozen feed, `ewridge` stays stable (`0.481` slope, `0.247` RMSE) because it centers every feature and keeps a persistent ridge. It issues a `ReadinessWarning` on stderr when regularization dominates `x1`'s coefficient, matching `low_support`.

**What to do.** Null out stale observations before the bank by comparing each value's observation timestamp against the row clock. Even better, join feeds on observation timestamps so outages leave nulls instead of forward-filled copies. Drop permanently constant features. On streams where features can go quiet, leave `rls` at its default `delta`, which keeps the slope while the feature is held, or use `ewridge`.

## A level far above its spread, and scales apart

<a id="level_over_spread"></a>
<a id="scales_apart"></a>
<a id="ridge_shrinks"></a>

**Models that do not center features lose accuracy when a feature's mean dwarfs its spread, and unstandardized ridge penalties over-shrink tiny-unit features.** A price near 5,000 moving by ~1 per row has a level 5,000 times its spread; a fractional return with standard deviation 0.001 has variance `1e-6`. One model never centers features internally (`rls`). At its default, with no prior, that costs it only digits: its fit is the same in any units. `glm` keeps an uncentered Gram matrix even under its default `standardize=True`, which centers only its slope penalty. `kalman`, `sgd`, `pa`, and `ftrl` skip centering when `standardize=False` or `fit_intercept=False`, and `expectile` skips centering when `fit_intercept=False`. Once a feature's offset or scale ratio exceeds a model's tolerance, accuracy degrades sharply.

| code | severity | fires when |
|---|---|---|
| `level_over_spread` | warning | a feature's `abs(mean) / std` exceeds the threshold for an uncentered model (see per-model limits) |
| `level_over_spread` | info | `abs(mean) / std` exceeds `1e6` on a model that centers features (the model itself loses nothing, though upstream arithmetic on raw values may lose precision) |
| `scales_apart` | warning | the ratio of the widest to narrowest feature spread exceeds the threshold for a model whose fit is not scale-free (see per-model limits) |
| `ridge_shrinks` | warning | on `ewridge`, `huber`, `quantile`, or `expectile` with an explicit unstandardized `ridge` (without `standardize=True`, on the default mean scale), the smallest ridge penalty is at least 25% of a feature's variance, shrinking that coefficient by a fifth or more; `ewridge`, `huber`, and `quantile` scale an unset ridge by each feature's variance, `expectile` defaults to `standardize=True`, and `glm` is excluded because its ridge sits on the sum scale |

Each per-model limit is the highest ratio at which out-of-sample R² (or expectile skill) dropped by no more than `0.05` across half-lives of 20, 200, and infinite. A prior given to `rls` decays alongside its sums, so its level threshold scales dynamically as `0.9·sqrt(W/delta_left)`, where `W` is the fit's accumulated weight and `delta_left` is the remaining undecayed prior. Without one, the default, `rls` has neither limit. To prevent false alarms on small groups, `level_over_spread` and `scales_apart` fire only when the observed ratio lies at least 5 standard errors beyond chance variation for that group size. For `ridge_shrinks`, a ridge equal to one quarter of feature variance cost `0.02` to `0.03` in R², while a ridge equal to the full variance cost `0.14`:

| model | level limit | spread-ratio limit |
|---|---|---|
| `ftrl`, `standardize=False` | 0.5 | 1.5 |
| `kalman`, `standardize=False` | 2 | 2 |
| `sgd`, `standardize=False` | 3 | 3 |
| `pa`, `standardize=False` | 3 | 2 |
| `ftrl`, `fit_intercept=False` | 1 | — |
| `kalman`, `fit_intercept=False` | 15 | — |
| `sgd`, `fit_intercept=False` | 2 | — |
| `pa`, `fit_intercept=False` | 15 | — |
| `glm` (default `standardize=True`) | `1e6` | — |
| `glm`, `standardize=False` | `1e6` | 15 |
| `glm`, `standardize=None` | 10 | — |
| `glm`, `fit_intercept=False` (`standardize=True` or `None`) | 8 | — |
| `rls`, `delta` above 0 | `0.9·sqrt(W/delta_left)` | 30 |
| `expectile`, `fit_intercept=False` (default `standardize=True`) | 250 | `1e6` |
| `expectile`, `fit_intercept=False` (`standardize=False` or `ridge=0`) | `1e6` | `1e6` |

Models that center features internally (`ewridge`, `lasso`, `huber`, `quantile`, `expectile` with an intercept, plus default `standardize=True` on `kalman`, `sgd`, `pa`, and `ftrl`) lost zero accuracy up to level-to-spread ratios of `1e12` to `1e14` and scale ratios of `1e8`. The only caveat is unstandardized ridge shrinkage, which `ridge_shrinks` catches. Under its default `standardize=True` with an intercept, `glm` centers its slope penalty and stays scale-free to `1e8`, while its uncentered Gram matrix holds precision through `1e6` before losing accuracy past `3e6`. Without an intercept, `expectile` solves an uncentered system whose Cholesky pivot floor fails past `1e6`, and its default standardized ridge penalizes raw mean squares past `250`.

See [A level far above its spread](explanation/how-data-quality-checks-work.md#a-level-far-above-its-spread) for why large offsets erode precision, distort `rls`'s prior, and stall step-size optimizers.

For `rls` with a prior, the check evaluates `r = (L/s)·sqrt(delta_left/W)` at the end of the pass. Here `delta_left` equals `delta·(1 − settled_frac)` (or full `delta` without decay), and `W` is the accumulated weight (`settled_frac` times `weight_sum_settled`, or `weight_sum` without decay). Scaling weights by 100× shifted the damage threshold 10× higher, confirming that `r` depends on total weight `W` rather than Kish size. Tested across half-lives of 200, 2,000, and infinite over 2,000 and 20,000 rows, R² loss over the final tenth of the stream followed one curve in `r`. It remained at or below `0.05` up to `r = 0.9`:

| `r` | R² lost over final tenth |
|---|---|
| 0.55 to 0.71 | 0.007 to 0.018 |
| 0.8 | 0.013 to 0.037 |
| 1.8 to 2.2 | 0.10 to 0.11 |
| past 5 | all of the feature's share |

This recipe compares `rls` with a prior (`delta=1`, no decay), `sgd(standardize=False)`, and `ewridge(ridge=1e-6)` (explicit absolute ridge) on a price near 5,000 paired with a fractional return:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate a price around 5,000 (spread ~1) and a fractional return (spread 0.001).
rng = np.random.default_rng(5)
n = 20_000
price = 5_000 + rng.standard_normal(n)
ret = 0.001 * rng.standard_normal(n)
y = 0.5 * (price - 5_000) + 300 * ret + 0.5 * rng.standard_normal(n)
pl.DataFrame({"price": price, "ret": ret, "y": y}).write_parquet("level.parquet")
lf = pl.scan_parquet("level.parquet")

# Define three specs to compare on raw vs. rescaled features.
specs = [
    rp.spec.rls(
        "rls", targets=["y"], features=["price", "ret"], half_life=float("inf"), delta=1.0
    ),
    rp.spec.sgd(
        "sgd", targets=["y"], features=["price", "ret"], half_life=500.0, standardize=False
    ),
    rp.spec.ewridge(
        "ewridge", targets=["y"], features=["price", "ret"], half_life=500.0, ridge=1e-6
    ),
]


# Helper: fit all specs, report check() findings, and print R² over the final 10,000 rows.
def run(query):
    """Fit every spec; print check()'s findings and each spec's R² over the last 10,000 rows."""
    bank = rp.ModelBank(specs)
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=5_000)).tail(10_000)
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    # Print each model's out-of-sample R², or its final withheld reason if null.
    for s in specs:
        pred = pl.col(s["name"]).struct.field("pred_y")
        r2 = out.select(1 - (pl.col("y") - pred).pow(2).mean() / pl.col("y").var()).item()
        why = out[s["name"]].struct.field("withheld_reason").cast(pl.String)
        print(f"{s['name']:8} R² {r2:.3g}" if r2 is not None else f"{s['name']:8} {why[-1]}")


# Compare raw inputs against centered price and return scaled by 1,000.
run(lf)
print("-- the price less its first value, the return in thousandths --")
run(lf.with_columns(pl.col("price") - pl.col("price").first(), pl.col("ret") * 1_000))
```

```text
warning level_over_spread rls price 4960.0
warning scales_apart rls ret 1020.0
warning level_over_spread sgd price 4960.0
warning scales_apart sgd ret 1020.0
warning ridge_shrinks ewridge ret 1.02
rls      R² 0.00487
sgd      R² -0.12
ewridge  R² 0.541
-- the price less its first value, the return in thousandths --
rls      R² 0.579
sgd      R² 0.57
ewridge  R² 0.578
```

`check()` flags both uncentered models for the `4,960` level-to-spread ratio on `price` and the `1,020×` scale gap between `price` and `ret` (`5,000` and `1,000` in the generator). Because `ewridge` centers internally, it reports only `ridge_shrinks` — its explicit absolute `1e-6` ridge matches the return's variance (leaving `ridge` unset scales the penalty by each feature's variance and keeps R² at `0.578` with no warning).

On raw inputs, `rls` achieves R² `0.005` and `sgd` drops to `−0.12`. Although per-step rate capping prevents `sgd` from diverging (uncapped R² was `−2e9`), every gradient step gets consumed by the 5,000 offset instead of learning slopes. For `rls`, its prior (`delta = 1`) pins both slopes near zero: `price`'s variation is swamped by its offset from the intercept, and `ret`'s total information `n·s²` is only `0.02` against `delta = 1`. A direct NumPy ridge solve with the exact same prior produces the identical `0.00487`, confirming that the prior — rather than floating-point error — caused the collapse. Fixing only `price` yields R² `0.435` and fixing only `ret` yields `0.149`, so both fixes are needed. Meanwhile `ewridge` drops from the `0.576` ceiling to `0.541` because its unstandardized ridge shrinks half of `ret`'s slope. After subtracting the initial price and scaling returns into thousandths, `check()` returns zero findings and all three models reach R² `0.57` to `0.58`. Leaving `delta` out does the same for `rls` with no change to the inputs.

**What to do.** Subtract a reference level before the bank (such as `pl.col("price") - pl.col("price").first()` or a fixed benchmark), or take first differences with `diff()` when changes are what matter ([Random walks](#random-walks)). Rescale features to comparable spreads manually or with streaming standardization ([Scale a feature by its spread](how-to/scale-a-feature-by-its-spread.md)), or enable `standardize=True` (already the default on `kalman`, `sgd`, `pa`, `ftrl`, `glm`, and `expectile`, and optional on `ewridge`, `huber`, and `quantile`).

## Duplicated and collinear features

<a id="duplicate"></a>
<a id="collinear"></a>

**When one feature is nearly a linear combination of others, predictions remain accurate while individual coefficients become arbitrary.** The data identify only the combined effect. How that effect splits across near-duplicate columns is driven by ridge regularization and noise, shifting unpredictably as new rows arrive.

| code | severity | fires when |
|---|---|---|
| `duplicate` | warning | (from `audit(pairs=True)`) two columns correlate at `0.999` or higher |
| `collinear` | warning (`info` for `ew_cov`) | the highest variance inflation factor or condition index of the solved design exceeds `30` on `ewridge` or `lasso` (checked once the Gram holds at least 10 Kish rows per coefficient) |

Clean designs with ten features correlated at `0.8` stayed at a variance inflation factor of `5.6` and a condition index of `7.6`. A near-duplicate `x0 + 0.1·N(0, 1)` (correlation `0.995`) yielded values of `92` to `113`, whereas adding `0.3` noise (correlation `0.957` to `0.963`) stayed at `10.9` to `13.7` and stayed unflagged. For `duplicate`, exact copies, affine rescalings (`100 × x + 3`), and copies with `0.03` noise (correlation `0.9995`) all fired, while `0.05` noise did not and clean columns peaked at `0.94`.

See [Collinear features leave the coefficients to chance](explanation/how-data-quality-checks-work.md#collinear-features-leave-the-coefficients-to-chance) for the underlying algebra. A feature's variance inflation factor is `1/(1 − R²ⱼ)`, where `R²ⱼ` is the R² of regressing that feature on all others. Belsley's condition indexes are the square roots of the scaled design's eigenvalue ratios relative to its largest eigenvalue. `check()` inspects the exact matrix each model solves:

- Models with an intercept center features first, so the solved design is their correlation matrix. Two independent features centered around `5,000` and `3,000` yield a centered condition index of `1.0` (versus `5,061` uncentered).
- Models fitted through the origin (`fit_intercept=False`) solve the raw uncentered design, where two constant-offset features are nearly proportional. `check()` therefore evaluates Belsley's uncentered index — computed directly on saved Grams by `rheon.gram.condition`, alongside `rheon.gram.vif` for variance inflation factors.

This recipe records one quantity twice — in dollars (`x0`) and in cents (`x2`) with slight measurement noise:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate x0 in dollars and x2 as the same quantity in cents plus slight noise.
rng = np.random.default_rng(9)
n = 20_000
x0 = rng.standard_normal(n)
x1 = rng.standard_normal(n)
x2 = 100 * x0 + 0.5 * rng.standard_normal(n)
y = 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)
pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y}).write_parquet("collinear.parquet")
lf = pl.scan_parquet("collinear.parquet")


# Helper: run pairwise audit and ridge regression, reporting R² and slope stability over the final 10,000 rows.
def run(features):
    """Fit an audit with pairs and a ridge regression; print the findings, R², and x0's
    coefficient over the last 10,000 rows, alone and with x2's share of the same effect."""
    audit = rp.spec.audit("audit", columns=features, pairs=True)
    model = rp.spec.ewridge(
        "ridge", targets=["y"], features=features, half_life=1_000.0, coef_every=1
    )
    bank = rp.ModelBank([audit, model])
    out = pl.concat(bank.fit_predict_batches(lf, chunk_size=5_000)).unnest("ridge").tail(10_000)
    # Print audit and model check() findings.
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    # Compare R², raw x0 coefficient range, and combined effect of x0 + 100 * x2.
    r2 = out.select(1 - (pl.col("y") - pl.col("pred_y")).pow(2).mean() / pl.col("y").var()).item()
    slope = out.select(pl.col("coef").list.get(1)).to_series()  # coef: [intercept, x0, x1, (x2)]
    whole = slope + 100 * out["coef"].list.get(3) if "x2" in features else slope
    print(
        f"R² {r2:.3f}; x0's coefficient from {slope.min():.2f} to {slope.max():.2f}; "
        f"x0's whole effect from {whole.min():.2f} to {whole.max():.2f}"
    )


# Compare fitting with both copies vs. dropping x2.
run(["x0", "x1", "x2"])
print("-- x2 dropped --")
run(["x0", "x1"])
```

```text
warning duplicate audit x2 1.0
warning collinear ridge x0 36500.0
R² 0.556; x0's coefficient from -5.57 to 9.20; x0's whole effect from 0.96 to 1.04
-- x2 dropped --
R² 0.556; x0's coefficient from 0.96 to 1.04; x0's whole effect from 0.96 to 1.04
```

The audit flags `x2` as a duplicate of `x0` (correlation `1.0`), and the ridge model reports a variance inflation factor of `36,500`. Prediction accuracy (`R² = 0.556`) is identical either way. With both columns included, however, `x0`'s individual coefficient swings wildly between `−5.57` and `9.20` even though the combined effect (`coef(x0) + 100 × coef(x2)`) stays tightly bounded between `0.96` and `1.04`. Dropping `x2` stabilizes `x0`'s slope directly at that true effect.

**Without a ridge, `ewridge` serves an exact dependence with the smallest coefficients that fit.** When one feature repeats another, is a line in it, or is a sum of others, every least-squares solution makes the same prediction on any row that keeps the relation. `ewridge(ridge=0)` predicts from the one whose coefficients are smallest in units of each feature's standard deviation: an exact copy gets half the slope. Three outputs mark it: `support_coef` of the features involved falls below `1` (`0.5` each for a pair), their `se_coef` rises by four to six orders of magnitude, and `bank.solve_failures()` counts the solve. A row that breaks the relation is not determined by the rows before it. Its `error_inflation_<t>` is in the thousands or more under a `window_size`, where the noise gate withholds it.

**On a long stream without decay the three marks come and go.** The rounding in the running sums grows with the rows and can pass for the missing variance, so a solve goes through as given. Over 200,000 rows, 32% of the solves with an exact line in another feature were counted, and 50% of those with an exact sum. A solve that is not counted can report a `support_coef` of `1` for every feature, and split the slopes differently. Its predictions are the same. The [`duplicate`](#duplicate) finding reads the correlations instead, and names a repeat or a line at any length.

**Two features closer than about `1e-7` of their spread are fitted as one, or the row is withheld.** `ewridge` solves from running sums of squares, which hold a difference that small only as rounding. Where the target does not depend on the difference, the predictions on most rows are those of one column, and only the sum of the two slopes means anything. Where the sums show that leaving the difference out costs more than a tenth of a standard error of the fit, the row's `withheld_reason` is `ill_conditioned`. Noise along the difference can cost that much too: with a target that did not depend on it, none to 9% of a stream's rows were withheld for pairs `1e-7` to `3e-7` apart, in short runs, and 30% in one of 60 streams. Pass the difference as a feature, or use [`rls`](models/regression.md#rls--recursive-least-squares), which works on the rows themselves and loses half as many digits on a pair this close.

**`huber` and `quantile` follow the same rule, and `expectile` most of it.** They solve weighted sums of the same kind, and withhold where the loss passes a tenth of a standard error of their own fit. `expectile` holds no residual scale in its one-pass sums, so there it withholds every pair too close to solve, needed or not, and serves only exact dependence. Its windows and refits hold their rows and compare as `ewridge` does.

**Many distinct features can be nearly dependent together, and are withheld the same way.** The powers of one variable up to the tenth are the usual case. On NIST's Filip dataset, `ewridge(ridge=0)` withholds 52 of the 82 rows, where `rls` recovers seven digits of the coefficients. Use `rls`, or features that overlap less, such as orthogonal polynomials.

**What the sums do not hold, they cannot show.** In the first five cases below, a row that is served carries no sign that it is off. Distances are in units of the features' spread. "Off" is the median distance from the best prediction, in residual standard deviations, for a target that needs the pair's difference.

| case | what `ewridge(ridge=0)` does |
|---|---|
| a pair closer than about `1e-9` | fits it as one, whatever the target does with the difference |
| a pair `1e-7` to `1e-6` apart, without decay | can solve it as given and count no failure, with the difference fitted only in part: at `3e-7`, 0.1 to 0.2 off over all of 100,000 rows; at `1e-7`, 0.8 to 1.0 off on the quarter to two thirds of rows not withheld |
| the same pair under a `window_size` | resolves less the shorter the window and the longer the stream: at `1e-6` under 40 rows, 0.1 off before row 5,000 and 0.5 to 0.7 after row 20,000 |
| a pair under a `window_size`, beside any feature whose mean is far from zero in units of its spread | withholds fewer of the rows it should: at `1e-7` under 400 rows, over rows 1,200 to 5,200, 9% to 23% beside a mean of 1,000 standard deviations, 65% to 80% without that feature |
| a target that has missed a row, under `target_gaps="pairwise"` | never withholds it for a close pair: at `1e-7`, with 0.1% of the target missing, 1.35 off and no row withheld |
| a line in a feature whose mean is about `1e9` times its standard deviation | can withhold some rows, since the stored values are themselves rounded by `5e-8` of the spread |

A window's sums are a difference of two that hold the rounding of every row so far; a `half_life` in its place keeps no such rounding. Subtracting a constant from a feature far from zero removes its part.

**What to do.** Drop one column from any duplicate pair. For collinear groups, keep the most interpretable feature, combine them into a meaningful summary (such as an average or spread), or increase `ridge`. If you care strictly about predictions and never inspect coefficients, collinearity causes no harm.

## Categories stored as numbers

<a id="few_values"></a>

**Linear models treat every numeric feature as an ordered quantity, forcing a straight line across integer category codes.** A venue ID numbered `0` through `4`, a day of the week, or a status flag is categorical. Its effect on the target has no reason to shift by equal steps from code `1` to `2` and from code `3` to `4`.

| code | severity | fires when |
|---|---|---|
| `few_values` | info | (from `audit`) a column takes 10 or fewer distinct values and at most 1 distinct value per 20 usable rows (for example, 2 values over 40 rows or 10 values over 200 rows), so unseen values are unlikely |

The severity is `info` because a binary `0`/`1` flag is already valid as a numeric indicator. Distinct counts remain exact up to `audit`'s `distinct_cap` (256 by default).

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate integer venue codes 0-4, each adding an unrelated offset to y.
rng = np.random.default_rng(12)
n = 20_000
venue = rng.integers(0, 5, n)
x = rng.standard_normal(n)
y = 0.5 * x + np.array([0.0, 1.0, -1.0, 0.5, 2.0])[venue] + rng.standard_normal(n)
pl.DataFrame({"venue": venue.astype(float), "x": x, "y": y}).write_parquet("venues.parquet")
lf = pl.scan_parquet("venues.parquet")


# Helper: run an audit on raw columns and evaluate ridge R² over the final 10,000 rows.
def run(query, features):
    """Fit an audit of the columns as they arrive, and a ridge regression on the features."""
    audit = rp.spec.audit("audit", columns=["x", "venue"])
    model = rp.spec.ewridge("ridge", targets=["y"], features=features, half_life=2_000.0)
    bank = rp.ModelBank([audit, model])
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=5_000)).unnest("ridge").tail(10_000)
    # Print audit findings and final out-of-sample R².
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    r2 = out.select(1 - (pl.col("y") - pl.col("pred_y")).pow(2).mean() / pl.col("y").var()).item()
    print(f"R² {r2:.3f}")


# Compare feeding venue as a raw integer vs. one-hot indicators.
run(lf, ["x", "venue"])
print("-- one indicator per venue but the first --")
indicators = [(pl.col("venue") == v).cast(pl.Float64).alias(f"venue_{v}") for v in range(1, 5)]
run(lf.with_columns(indicators), ["x", "venue_1", "venue_2", "venue_3", "venue_4"])
```

```text
info few_values audit venue 5.0
R² 0.223
-- one indicator per venue but the first --
info few_values audit venue 5.0
R² 0.562
```

The audit flags 5 distinct values in `venue` (and continues flagging the raw column after the fix). Feeding `venue` directly as a continuous number caps R² at `0.223`. Replacing it with four binary indicators — leaving venue `0` as the baseline absorbed by the intercept — lifts R² to `0.562`, matching the noise ceiling.

**What to do.** One-hot encode categorical integers in Polars before the bank using `(pl.col("venue") == v).cast(pl.Float64)` for every category except one reference level. Including all levels makes the indicators sum to 1, introducing collinearity with the intercept just like a [constant feature](#constant-and-frozen-features). When a column has many categories, pass it to the spec's `group` parameter instead to fit a separate model per category.

## Random walks

<a id="random_walk"></a>

**Regressing one independent random walk on another manufactures a spurious slope with an arbitrarily large t-statistic.** Because random walks (such as raw asset prices) wander over long stretches, two unrelated walks drift together or apart by pure chance, fooling least squares into reporting high statistical significance (Granger and Newbold 1974). The Dickey-Fuller test (Dickey and Fuller 1979) evaluates the t-statistic on `ρ − 1` when regressing a series on its own lag. A unit-root random walk (`ρ = 1`) sits near `0`, whereas independent white noise sits near `−sqrt(n)`.

| code | severity | fires when |
|---|---|---|
| `random_walk` | warning | (from `audit`) the column shows statistically significant lag-1 persistence (`t = r·sqrt(n − 2)/sqrt(1 − r²)` above `1.96`) and its Dickey-Fuller statistic exceeds the MacKinnon (2010) 1% finite-sample critical value `tau_c(n)` (approaching `−3.43` at large `n`) |

Because `random_walk` triggers on failure to reject a unit root at the 1% level, its miss rate on a true random walk is 1 in 100. White noise triggers at most ~1% of the time at any length (failing the persistence screen), while true random walks are detected after roughly a dozen pairs. Stationary 2,000-row streams stayed at or below `−6.5` even at lag-1 autocorrelation `0.95`. Monotonic counters and epoch-second clocks fit with zero residual and yield `+inf`.

See [Random walks make a relation out of drift](explanation/how-data-quality-checks-work.md#random-walks-make-a-relation-out-of-drift) for why spurious t-statistics grow with sample length.

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate two completely independent random walks.
rng = np.random.default_rng(2)
n = 5_000
pl.DataFrame(
    {"x": rng.standard_normal(n).cumsum(), "y": rng.standard_normal(n).cumsum()}
).write_parquet("walks.parquet")
lf = pl.scan_parquet("walks.parquet")


# Helper: run an audit and un-decayed OLS, then compute slope, t-statistic, and R² from the saved Gram.
def run(query):
    """Fit an audit and plain least squares; print the findings, the slope and its t."""
    audit = rp.spec.audit("audit", columns=["x", "y"])
    ols = rp.spec.ewridge("ols", targets=["y"], features=["x"], half_life=float("inf"), ridge=1e-9)
    bank = rp.ModelBank([audit, ols])
    bank.fit(query)
    # Print audit findings.
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    # Solve from the saved Gram to inspect the slope's t-statistic and R².
    g = bank.gram("ols")[0]  # final Gram matrix
    coef = rp.gram.solve(g, ridge=1e-9)  # [intercept, slope]
    stats = rp.gram.coef_stats(g, coef)  # t-statistics and R² derived from the Gram
    print(f"slope {coef[1]:.3f}, t {stats['t'][1]:.1f}, R² {stats['r2']:.3f}")


# Compare raw random-walk levels against first differences.
run(lf)
print("-- both differenced --")
run(lf.select(pl.col("x").diff(), pl.col("y").diff()))
```

```text
warning random_walk audit x -1.06
warning random_walk audit y -1.84
slope -0.228, t -10.9, R² 0.023
-- both differenced --
slope -0.014, t -1.0, R² 0.000
```

The audit flags both `x` and `y` as unit-root random walks (Dickey-Fuller statistics `−1.06` and `−1.84`). Regressing raw levels produces a phantom slope of `−0.228` with `t = −10.9`. Differencing both columns removes the spurious correlation (`slope = −0.014`, `t = −1.0`, `R² = 0.000`), while the model automatically skips the initial null row created by `diff()`.

**What to do.** Difference non-stationary levels with `diff()` in Polars before the bank, or replace them with deviations from a moving mean such as `pl.col("x") - rp.ops.ewm_mean("x", ...)`. Regress target changes on feature changes. Genuine mean-reverting levels (such as a cointegrated spread between two prices) reject the unit-root test and will not trigger `random_walk`.

## Heavy tails

<a id="heavy_tails"></a>

**Squared-error models chase extreme observations, distorting coefficients, residual scale `sigma`, Gaussian intervals, and `drift` detectors.** A handful of outliers can pull least-squares slopes far off target, inflate `sigma` (and therefore `pred ± z·sigma`), and trigger false alarms in detectors scaled by `sigma`.

| code | severity | fires when |
|---|---|---|
| `heavy_tails` | info | (from `audit`) excess kurtosis reaches `5` or higher, or any value sits at least `10` robust standard deviations (`1.4826 × MAD`) from the median (reports the robust z if that triggered, otherwise excess kurtosis) |

Clean Gaussian columns stayed below excess kurtosis `3.8` (in 50-row groups) and robust z `5.6`. Across ten seeds of 2,000 rows, Student-t noise with 3 degrees of freedom (infinite theoretical kurtosis) yielded maximum robust z values of `10` to `25` and excess kurtosis of `6` to `43`. A single 30-sigma outlier produced a robust z of `29`.

See [Heavy tails move a squared loss](explanation/how-data-quality-checks-work.md#heavy-tails-move-a-squared-loss) for why outliers destabilize least squares and `sigma` while conformal intervals hold nominal coverage, and see [Are its tails heavy?](DIAGNOSTICS.md#are-its-tails-heavy) for calibrated `drift` thresholds under heavy tails.

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = 0.5 * x + heavy-tailed Student-t(2) noise (constant relation, extreme outliers).
rng = np.random.default_rng(4)
n = 50_000
x = rng.standard_normal(n)
y = 0.5 * x + 0.3 * rng.standard_t(2, n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("tails.parquet")
lf = pl.scan_parquet("tails.parquet")

# Configure an audit alongside ewridge (with sigma, drift, and 90% conformal intervals) and huber.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=5.0, half_life=200.0, coef_every=1)
specs = [
    rp.spec.audit("audit", columns=["x", "y"]),
    rp.spec.ewridge(
        "ewridge", **common, emit_sigma=True, emit_drift=True, drift_threshold=20.0, conformal=0.9
    ),
    rp.spec.huber("huber", **common),
]
# Stream through all specs and print audit findings.
bank = rp.ModelBank(specs)
out = pl.concat(bank.fit_predict_batches(lf, chunk_size=10_000)).tail(40_000)
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)

# Compare Gaussian vs. conformal 90% interval coverage and count false drift flags.
ew = out.unnest("ewridge")
gaussian = ew.select(
    ((pl.col("y") - pl.col("pred_y")).abs() <= 1.645 * pl.col("sigma_y")).mean()
).item()
conformal = ew.select(pl.col("y").is_between(pl.col("lo_y"), pl.col("hi_y")).mean()).item()
flagged = ew.select(pl.col("drift_y").sum()).item()
print(f"90% interval from sigma covers {gaussian:.3f}; conformal covers {conformal:.3f}")
print(f"sigma from {ew['sigma_y'].min():.3g} to {ew['sigma_y'].max():.3g}; drift flagged {flagged}")
# Compare 99th-percentile slope error from the true 0.5 for ewridge vs. huber.
for name in ["ewridge", "huber"]:
    slope = out.select(pl.col(name).struct.field("coef").list.get(1))  # coef: [intercept, x]
    within = slope.select((pl.all() - 0.5).abs().quantile(0.99)).item()
    print(f"{name:8} slope: 99% of rows within {within:.3f} of 0.5")
```

```text
info heavy_tails audit y 175.0
90% interval from sigma covers 0.952; conformal covers 0.899
sigma from 0.52 to 6.99; drift flagged 0
ewridge  slope: 99% of rows within 0.224 of 0.5
huber    slope: 99% of rows within 0.045 of 0.5
```

The audit flags `y` for a value `175` robust standard deviations from the median. Over the final 40,000 rows, the Gaussian 90% interval built from `sigma` over-covers at `95.2%` because spikes whip `sigma` between `0.52` and `6.99`, while `conformal` hits `89.9%`. Capped Page-Hinkley (`cap=4.0`) absorbs single-row outlier spikes so `drift` triggers 0 false alarms at `drift_threshold=20` while the true slope stays constant. Meanwhile `huber` keeps its slope within `0.045` of `0.5` on 99% of rows — five times tighter than `ewridge`'s `0.224`.

**What to do.** Switch to `huber` or `quantile` when coefficient stability matters, and use `conformal` for distribution-free prediction intervals. Increase `drift_threshold` until a known stable period triggers zero false alarms. You can clip extreme feature values at physical bounds via `pl.col("x").clip(lo, hi)` before the bank; clip targets only when extremes are known data errors, because clipping true target tails biases predictions toward the center.

## One value that holds most of the spread

<a id="dominant_value"></a>

**One bad value can decide a squared-loss fit, whatever row it comes on.** A feature of ordinary numbers with one `1e6` in it has a slope that is mostly a fit of that row, and with no `half_life` it stays that way. `check()` finds this from what every bank already keeps of a column (its count, mean, spread and range), so no `audit` spec is needed.

The test reads the value farthest from the mean. With `d` its distance from the mean, `n` the column's usable values and `m2` their squared deviations from the mean:

```
R = d² n / ((n − 1) m2)    the share of m2 that goes if the value goes
t² = (n − 2) R / (1 − R)   its externally studentized residual, t on n − 2 degrees of freedom
p = min(1, n · P(|T| > t))
```

It is Grubbs' test, with the share of the spread read beside it.

| code | severity | fires when |
|---|---|---|
| `dominant_value` | warning | one value holds `R ≥ 0.9` of a column's squared deviation from its mean, and `p` is under the one-sided normal tail at 5 standard errors (2.87e-7) |
| `dominant_value` | info | the same with `0.5 < R < 0.9` |
| `dominant_value` | info | every usable value but one is the same, as near as the running moments tell (an indicator seen once reads this way too), and the spec's other groups do not show that one to be ordinary |

**Which columns.** Each spec's features and targets, per group, and an `audit` spec's columns where it did not already report `heavy_tails`. Weights, bracket ends, class labels and a `seqtest`'s target are not read. Every row fed counts, a skipped row and a row of weight 0 among them, so the message says when some rows taught nothing. A value past `1e100` is [missing](#the-range-of-numbers), so it is never the value reported.

**One value but one, in a spec with groups.** Small groups of counts or codes are one value but one by chance. So the line is held back where the one value lies inside the range the column takes over the spec's other groups. A group shows that range only if the column varies there and no one value holds it. A constant group does not, nor one of fewer than three values, nor one with a `dominant_value` of its own. So the same placeholder once in several otherwise constant groups is said in each, and a glitch of `1e6` in one is said too. Where no group shows a range, the line is said. `check(group=...)` reads every group of the spec for this, so its answer matches the full one.

Two cases go quiet. A column held at its own level in each group, such as a tick size, can have a wrong value that another group's range covers. And a value that a group holds twice or more, among values that vary, is in that group's range. An [`audit` spec](how-to/check-data-quality.md) can report a repeated placeholder as [`sentinel`](#sentinel).

**The distance in the message** is from the mean of the other values, in their standard deviations. Past about 1e7 of those a double's squared deviations no longer hold the others' share, and the message says "over" a figure it is sure of. A value past `2^53` (the extreme 64-bit integers, the largest 32-bit float) hides the others' spread altogether, so it is never read as an indicator.

**False alarms.** On normal data at most one column in 3.5 million is reported, per group and per call of `check()`. Seeded runs of 2,000 columns each of 3, 4, 5, 10, 30 and 100 values reported none. Neither did GARCH-like columns, or indicators seen more than once. Data with truly heavy tails do get the finding, and truthfully: of 2,000 log-normal columns, 2% held most of their spread in one value at 10 values and 15% at 30. Short discrete columns are often one value but one by their ties. Of 2,000 Poisson columns of mean 5, a third at 3 values were, 6% at 4, 1% at 5 and none from 10. As 2,000 groups of one spec they get no line, since the other groups show those values to be ordinary. Alone, or beside only a few groups, such a column gets the `info` line, and so does a two-valued column when every group has 3 rows.

**What it does not see.** Only the one farthest value is read. Two or three wild values on the same side hide each other, and so do a level shift and a sentinel on many rows. An [`audit` spec](how-to/check-data-quality.md) sees more of these, as [`heavy_tails`](#heavy_tails) and [`sentinel`](#sentinel). A value 1,000 standard deviations off among 3 or 4 values is under the level and goes unreported, and among 5 it is found.

This recipe puts one `1e6` on the second row of `x1`:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate y = 1.0 * x0 + 0.5 * x1 + noise, with one bad x1 on the second row.
rng = np.random.default_rng(13)
n = 20_000
x0 = rng.standard_normal(n)
x1 = rng.standard_normal(n)
y = 1.0 * x0 + 0.5 * x1 + rng.standard_normal(n)
x1[1] = 1e6
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("glitch.parquet")
lf = pl.scan_parquet("glitch.parquet")


# Helper: fit an un-decayed ridge; return the bank, its coefficients and R².
def run(query):
    """Fit a ridge regression; return the bank, the final coefficients and R²."""
    model = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=float("inf"))
    bank = rp.ModelBank([model])
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=5_000)).unnest("ridge").tail(10_000)
    r2 = out.select(1 - (pl.col("y") - pl.col("pred_y")).pow(2).mean() / pl.col("y").var()).item()
    return bank, dict(bank.coef().select("term", "coef").iter_rows()), r2


# 1. Fit on the raw feed.
bank, coef, r2 = run(lf)
found = bank.check().filter(code="dominant_value")
for row in found.select("severity", "code", "column", pl.col("value").round_sig_figs(3)).iter_rows():
    print(*row)
print(f"left alone:     x0 {coef['x0']:.2f}, x1 {coef['x1']:.3f}, R² {r2:.3f}")

# 2. Null the one bad value and fit a new bank.
fixed = lf.with_columns(pl.when(pl.col("x1") != 1e6).then(pl.col("x1")).alias("x1"))
bank, coef, r2 = run(fixed)
print(f"value made null: x0 {coef['x0']:.2f}, x1 {coef['x1']:.3f}, R² {r2:.3f}")
print(f"findings after the fix: {bank.check().height}")
```

```text
warning dominant_value x1 1.0
left alone:     x0 1.01, x1 0.000, R² 0.446
value made null: x0 1.01, x1 0.508, R² 0.561
findings after the fix: 0
```

The one value holds all but a rounding of `x1`'s spread, and the fit reads nothing else from `x1`: its slope is `0.000` against a true `0.5`. Null it and fit a new bank, and the slope returns.

**What to do.** The finding cannot say whether the value is wrong. If it is (a unit slip, a placeholder, a bad print), correct or null it where the column is built and fit again; the message gives the Polars expression that finds its row. If it is real, a finite `half_life` makes the fit forget it, slowly for a large value. With a squared loss, a value `z` standard deviations off takes up to about `2 log2(z)` half-lives. On `ewridge` that measured about 10, 20 and 35 half-lives at `z` of 100, 10,000 and 1,000,000. `kalman` needs both its `half_life` and its `coef_half_life` finite. Or transform the column before the bank, with a log or a [clip](#heavy-tails) at physical bounds. The finding reads every row ever fed, so a half-life does not clear it.

## Leakage

**Any feature that incorporates future target information invalidates every out-of-sample metric.** Common causes include joining the target under a second column name, computing a window over future rows, or learning a forward target early (Kaufman, Rosset, and Perlich 2012). `check()` flags the first two whenever a feature correlates almost perfectly with a target; preventing the third requires setting `embargo` on the spec.

| code | severity | fires when |
|---|---|---|
| `leakage` | warning | a feature correlates with a target at `0.9999` or higher in an `ewridge`, `lasso`, or `ew_cov` Gram, or across `marginal` pairs |

Clean fits with R² = `0.99` stayed at correlation `0.991`, whereas a target plus `0.001` standard deviations of noise reached `0.999999`. The finding stays at `warning` rather than `error` because near-unit correlation also arises legitimately in two cases. First, very low-noise relations with R² `0.9998` or higher (such as `y = 2x + 0.01 N(0, 1)` at `0.99999`) cross the threshold. Second, un-decayed random walks regressed on their own previous row cross it over long streams (1 of 10 seeds at 10,000 rows, 5 at 30,000, and 9 at 100,000).

See [A target that looks ahead leaks without its embargo](explanation/how-data-quality-checks-work.md#a-target-that-looks-ahead-leaks-without-its-embargo) for why a `k`-row forward target needs `embargo=k`. Because a precomputed target column carries no metadata about its look-ahead, you must supply `embargo` explicitly ([Learn targets known late](how-to/learn-targets-known-late.md)).

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate pure white-noise returns (zero true predictability over the next 10 rows).
rng = np.random.default_rng(8)
n = 20_000
pl.DataFrame({"t": np.arange(n, dtype=float), "r": rng.standard_normal(n)}).write_parquet(
    "returns.parquet"
)
# Build a 10-row forward target, a leaking feature (shifted the wrong way), and a valid past feature.
lf = pl.scan_parquet("returns.parquet").with_columns(
    fwd=pl.col("r").rolling_mean(10).shift(-10),  # forward target: mean return over the next 10 rows
    past_bad=pl.col("r")
    .rolling_mean(10)
    .shift(-10),  # bug: shifted forward instead of backward, copying the target
    past=pl.col("r").rolling_mean(10),  # valid backward mean over the last 10 rows
)


# Helper: fit a ridge regression on fwd and print check() findings and out-of-sample R².
def run(feature, **embargo):
    """Fit a ridge regression of fwd on one feature; print the findings and the R²."""
    spec = rp.spec.ewridge(
        "m", targets=["fwd"], features=[feature], clock="t", gap_cap=5.0, half_life=50.0, **embargo
    )
    bank = rp.ModelBank([spec])
    out = pl.concat(bank.fit_predict_batches(lf, chunk_size=5_000)).unnest("m")
    # Compute out-of-sample R² over rows with both target and prediction.
    out = out.drop_nulls(["fwd", "pred_fwd"])
    r2 = out.select(
        1 - (pl.col("fwd") - pl.col("pred_fwd")).pow(2).mean() / pl.col("fwd").var()
    ).item()
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    print(f"{feature}, {'embargo 10' if embargo else 'no embargo'}: R² {r2:.3f}")


# Compare the leaking feature, the valid feature without embargo, and the valid feature with embargo=10.
run("past_bad")
run("past")
run("past", embargo=10.0)  # hold each row 10 rows before learning its target
```

```text
warning leakage m past_bad 1.0
past_bad, no embargo: R² 1.000
past, no embargo: R² 0.061
past, embargo 10: R² -0.114
```

`check()` immediately flags `past_bad` at correlation `1.0`, matching its `1.000` R². Fixing the feature direction removes the direct copy, yet without an embargo the pure-noise stream still reports a spurious R² of `0.061` — timing leakage that correlation checks cannot detect. Adding `embargo=10.0` exposes the truth (`R² = −0.114`, since fitting noise at `half_life=50` predicts worse than the mean).

**What to do.** Ensure every feature reads only rows at or before the current clock, and audit every `shift(-k)` in your query. Set `embargo` to at least the target's look-ahead horizon, or pass a [formula target](GLOSSARY.md#fitting-a-model) so the bank enforces an `embargo` at least as long as its `window_size`. Treat an unexpectedly high R² on a noisy problem as a leakage warning in itself.

## The clock

<a id="step_back"></a>
<a id="resets"></a>
<a id="duplicate_stamps"></a>
<a id="gaps"></a>
<a id="irregular_clock"></a>

**Because clocked models decay weights by elapsed clock time, backward steps, duplicate timestamps, and gaps directly change what a model learns.** Each learned row's weight halves every `half_life` clock units. Identical timestamps incur zero decay, backward steps have no valid elapsed time, and long outages would erase the entire fit without a cap. Your spec's clock policy governs each event, and `check()` reports what occurred ([Handle sessions, gaps and steps back](how-to/handle-sessions-gaps-and-steps-back.md)).

| code | severity | fires when |
|---|---|---|
| `step_back` | warning | the clock stepped backward within a group (triggering a reset under `restart_after_step_back` or skipping a late row under `on_step_back="skip"`) |
| `resets` | info | a model reset to empty state at a `session_gap="reset"` boundary or a backward step |
| `duplicate_stamps` | info | (from `audit`) a row shares the exact same clock timestamp as the preceding row |
| `gaps` | info | (from `audit`) a clock step reaches or exceeds `gap_cap` |
| `irregular_clock` | info | (from `audit`) the coefficient of variation of regular clock steps is `0.5` or higher |

For `irregular_clock`, exponentially spaced random arrivals produce coefficients of variation of `0.96` to `1.04`, whereas uniformly jittered steps in `[0.5, 1.5]` stay at `0.29`.

**How clock events affect learning:**

- **Backward steps:** Under the default policy (`on_step_back="error"` with `restart_after_step_back` unset), the bank refuses the entire chunk before learning any row. Setting `restart_after_step_back` resets the model whenever a backward jump exceeds that threshold. Smaller backward steps either raise an error (`on_step_back="error"`) or are skipped as stale (`on_step_back="skip"`, writing an all-null output row without advancing clock or model state).
- **Duplicate timestamps:** Zero elapsed time passes between tied rows, so neither decays relative to the other and clock windows group them together. This is natural for simultaneous trades in the same millisecond, but double-counts duplicate feed messages.
- **Capped gaps:** Any step reaching `gap_cap` decays by at most `gap_cap` and triggers a clock break, clearing positional lag buffers because the previous row no longer represents the immediately preceding instant.
- **Irregular spacing:** Half-lives specified in clock units automatically adjust for irregular arrival rates, whereas row-counted lags and windows span variable durations of wall-clock time.

**Inspecting raw clock statistics with `audit`.** `bank.audit(table="clock")` records raw uncapped steps (so `step_max` shows the true longest quiet spell rather than `gap_cap`, returned as `Duration` columns on `Datetime` clocks). Because `audit` enforces the same step-back policy as any model, pass `restart_after_step_back=0.0` if you want it to count backward steps in `step_back` and `resets` instead of aborting on the first out-of-clock row.

This recipe simulates irregular millisecond-stamped trades with 1% duplicate messages and 0.5% delayed rows:

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate irregular millisecond-stamped trades with 1% duplicates and 0.5% out-of-order late rows.
rng = np.random.default_rng(6)
n = 10_000
t = np.cumsum(rng.exponential(20.0, n)).round()
x = rng.standard_normal(n)
trades = pl.DataFrame({"t": t, "x": x, "y": 0.5 * x + rng.standard_normal(n)})
# Delay 0.5% of rows by 2-5 positions and duplicate 1% of rows.
place = np.arange(n, dtype=float)
late = rng.random(n) < 0.005
place[late] += rng.integers(2, 6, late.sum())
resent = trades.with_columns(place=place + 0.5).filter(pl.Series(rng.random(n) < 0.01))
pl.concat([trades.with_columns(place=place), resent]).sort("place").drop("place").write_parquet(
    "trades.parquet"
)
lf = pl.scan_parquet("trades.parquet")

# Define an audit and ridge spec sharing clock="t" and gap_cap=200.
audit = rp.spec.audit("audit", columns=["x", "y"], clock="t", gap_cap=200.0)
model = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x"], clock="t", gap_cap=200.0, half_life=5_000.0
)

# 1. Default policy: the bank rejects the stream at the first backward step.
try:
    rp.ModelBank([audit, model]).fit(lf)
except ValueError as err:
    print(str(err).split(". ")[0])

# 2. Setting restart_after_step_back=0.0 resets the model on every late row (audit omitted to avoid refusal).
restarting = rp.spec.ewridge(
    "ridge",
    targets=["y"],
    features=["x"],
    clock="t",
    gap_cap=200.0,
    half_life=5_000.0,
    restart_after_step_back=0.0,
)
bank = rp.ModelBank([restarting])
bank.fit(lf)
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)

# 3. Fix: deduplicate rows and sort into clock order before feeding the bank.
fixed = lf.unique(maintain_order=True).sort("t", maintain_order=True)
bank = rp.ModelBank([audit, model])
bank.fit(fixed)
shown = bank.check().select("severity", "code", "spec", "column", pl.col("value").round_sig_figs(3))
for row in shown.iter_rows():
    print(*row)
fed, learned = bank.summary("ridge").select("rows_fed", "rows_learned").row(0)
print(f"rows fed {fed}, learned {learned}")
```

```text
spec "audit": clock column "t" steps back by 1 at row 185 (counting from 0), and restart_after_step_back is not set, so the bank refused the chunk and learned none of it
warning step_back ridge t 65.0
info resets ridge t 65.0
info duplicate_stamps audit t 0.0248
info irregular_clock audit t 0.969
rows fed 10000, learned 10000
```

Under the default policy, the bank aborts at row 185 and names the exact step-back. Allowing resets on any backward step (`restart_after_step_back=0.0`) lets the run finish, but `check()` flags 65 resets — each wiping out the learned fit. Deduplicating and sorting fixes both problems so all 10,000 unique trades are learned once. The remaining `info` findings (`duplicate_stamps` at `2.5%` and `irregular_clock` at `0.97`) accurately reflect legitimate same-millisecond trades and Poisson arrivals.

**What to do.** Sort each group into clock order before the bank using `sort("t", maintain_order=True)`, and remove duplicate messages with `unique(maintain_order=True)` (or `unique(subset=[...])` on row-identifying keys). Reserve `restart_after_step_back` for genuine stream resets such as replayed days, supply a `session` column whenever clocks reset across sessions, and set `gap_cap` to the longest quiet interval that should apply full exponential decay.

## Too little data for the fit

<a id="few_rows"></a>
<a id="group_sizes"></a>
<a id="never_settled"></a>
<a id="below_min_weight"></a>
<a id="withheld"></a>

**Every group needs enough rows to identify its coefficients, and every decaying spec needs a half-life long enough to clear `min_weight`.** Because each group maintains an independent model, a sparse group with two trades cannot solve for three parameters. A half-life too short for the arrival rate caps accumulated weight below `min_weight` forever. Conversely, a half-life far longer than the stream leaves `settled_frac` low and the fit far from steady state.

| code | severity | fires when |
|---|---|---|
| `few_rows` | warning | a regression group learned fewer rows than its number of coefficients per target |
| `group_sizes` | info | the largest group learned at least `100×` as many rows as the smallest group |
| `never_settled` | warning | a model elapsed less than one half-life of clock (`settled_frac < 0.5`) |
| `below_min_weight` | warning | the model's steady-state weight ceiling (`weight_sum_settled`) falls below `min_weight`, keeping predictions null |
| `withheld` | warning | the model's final row had its predictions withheld (naming the reason) |

See [Too little data leaves the fit to the ridge](explanation/how-data-quality-checks-work.md#too-little-data-leaves-the-fit-to-the-ridge) for the steady-state weight ceiling formula, and [Warm-up gates](MODELS.md#warm-up-gates) for all gate defaults.

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# Simulate 40 stocks sharing y = 0.5 * x0 + 0.3 * x1 + noise: 4 liquid stocks (5,000 rows) and 36 illiquid (2 rows).
rng = np.random.default_rng(10)
rows = [5_000] * 4 + [2] * 36
stock = np.repeat([f"S{i:02d}" for i in range(40)], rows)
n = len(stock)
x0, x1 = rng.standard_normal(n), rng.standard_normal(n)
y = 0.5 * x0 + 0.3 * x1 + rng.standard_normal(n)
# Interleave all stocks onto one shared clock.
order = rng.permutation(n)
pl.DataFrame(
    {
        "t": np.arange(n, dtype=float),
        "stock": stock[order],
        "x0": x0[order],
        "x1": x1[order],
        "y": y[order],
    }
).write_parquet("stocks.parquet")
lf = pl.scan_parquet("stocks.parquet")
small = [f"S{i:02d}" for i in range(4, 40)]


# Helper: fit grouped ewridge with min_weight=10 and report findings and small-stock prediction coverage.
def run(query, group):
    """Fit a regression per group; count the findings by code, and the small stocks' predictions."""
    spec = rp.spec.ewridge(
        "ridge",
        targets=["y"],
        features=["x0", "x1"],
        group=group,
        half_life=float("inf"),
        min_weight=10.0,
    )
    bank = rp.ModelBank([spec])
    out = pl.concat(bank.fit_predict_batches(query, chunk_size=5_000)).unnest("ridge")
    # Count findings per code and measure what share of illiquid-stock rows received predictions.
    for row in bank.check().group_by("severity", "code", maintain_order=True).len().iter_rows():
        print(*row)
    predicted = out.filter(pl.col("stock").is_in(small))["pred_y"].is_not_null().mean()
    print(f"the small stocks' rows predicted: {predicted:.0%}")


# 1. Compare fitting each stock independently vs. pooling the 36 small stocks into one group.
run(lf, "stock")
print("-- the small stocks pooled into one group --")
pooled = lf.with_columns(
    pool=pl.when(pl.col("stock").is_in(small)).then(pl.lit("rest")).otherwise("stock")
)
run(pooled, "pool")

print("-- half-lives that do not suit the stream --")
# 2. Demonstrate a half-life too short for min_weight and a half-life far longer than the stream.
specs = [
    rp.spec.ewridge(
        "short",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=5.0,
        half_life=2.0,
        min_weight=10.0,
    ),
    rp.spec.ewridge(
        "long", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=100_000.0
    ),
]
# Fit both specs and inspect their check() warnings and thresholds.
bank = rp.ModelBank(specs)
bank.fit(lf)
shown = bank.check().select(
    "severity", "code", "spec", pl.col("value").round_sig_figs(3), "threshold"
)
for row in shown.iter_rows():
    print(*row)
```

```text
warning few_rows 36
warning withheld 36
info group_sizes 1
the small stocks' rows predicted: 0%
-- the small stocks pooled into one group --
the small stocks' rows predicted: 86%
-- half-lives that do not suit the stream --
warning below_min_weight short 3.41 10.0
warning withheld short None None
warning never_settled long 0.13 0.5
```

Grouped individually, all 36 thin stocks learn only 2 rows for 3 parameters, so none of them is ever solved, triggering `few_rows` and `withheld` on every one (plus `group_sizes` for the `2,500×` imbalance) and leaving 0% of their rows predicted. Pooling them into one `"rest"` group clears every warning and predicts 86% of their rows (withholding only the first 10 warm-up rows). In the second test, `half_life=2` caps steady-state weight at `3.41` — permanently below `min_weight=10` — while `half_life=100_000` over `20,072` rows reaches only `settled_frac = 0.13`.

**What to do.** Pool thin groups with `pl.when` before the bank (or reduce feature count for sparse groups). Choose a `half_life` long enough to clear `min_weight` at your stream's arrival rate, or lower `min_weight`. When a stream is shorter than one half-life, supply more history or shorten `half_life`.

## Delayed conformal feedback

<a id="conformal_delay"></a>

**A fixed `conformal_rate` swings and widens conformal intervals when many rows
wait for their labels.** Under `embargo` or `label_clock`, each row is scored
against the interval it was shown, so the conformal multiplier learns of a miss
only `n` rows later. Let `g(alpha)` be the Gaussian density of `|Z|` at the
requested coverage level, halved for asymmetric intervals. Once the delayed
loop gain `rate * g(alpha) * n` passes 1.0 (approaching the linear stability
edge near 1.57), the multiplier overshoots, then undershoots, and the mean
interval width grows.

| code | severity | fires when |
|---|---|---|
| `conformal_delay` | warning | a spec with `conformal` and a fixed numeric `conformal_rate` has enough rows waiting under `embargo` or `label_clock` that `rate * g(alpha) * n >= 1.0` |

[Under a long delay](DIAGNOSTICS.md#how-wide-is-its-error) derives the loop
gain and the delay-aware step.

```python
import numpy as np
import polars as pl

from rheon import polars as rp

# A stream whose labels arrive 300 rows late, with 90% conformal intervals.
rng = np.random.default_rng(19)
n = 12_000
x0 = rng.standard_normal(n)
y = 1.0 * x0 + rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "y": y}).write_parquet("delayed.parquet")
lf = pl.scan_parquet("delayed.parquet")


def run(label, rate):
    """Fit a delayed ridge with conformal intervals; print check() findings, coverage and width."""
    # Configure the delayed spec and fit in streaming batches.
    spec = rp.spec.ewridge(
        "ridge",
        targets=["y"],
        features=["x0"],
        clock="t",
        gap_cap=10.0,
        half_life=500.0,
        embargo=300.0,
        conformal=0.9,
        conformal_rate=rate,
    )
    bank = rp.ModelBank([spec])
    out = pl.concat(bank.fit_predict_batches(lf, chunk_size=4_000)).unnest("ridge").tail(8_000)

    # Report check() findings and empirical interval width.
    shown = bank.check().select(
        "severity", "code", "spec", "column", pl.col("value").round_sig_figs(3)
    )
    for row in shown.iter_rows():
        print(*row)
    cov = ((out["y"] >= out["lo_y"]) & (out["y"] <= out["hi_y"])).mean()
    half_width = ((out["hi_y"] - out["lo_y"]) / 2).mean()
    print(f"{label:12} covered {cov:.1%}, mean half-width {half_width:.2f}")


# Compare a fixed rate against the delay-aware default.
run("fixed 0.05", 0.05)
run("auto", "auto")
```

```text
warning conformal_delay ridge t 3.09
fixed 0.05   covered 89.2%, mean half-width 3.60
auto         covered 89.7%, mean half-width 1.62
```

With 300 rows waiting, a fixed rate of `0.05` gives a loop gain of `3.09`,
past the stability edge: `check()` warns, and the mean half-width more than
doubles to `3.60` against the true Gaussian half-width of `1.64`. `"auto"`, the default
on a delayed spec, scales the step by the waiting count, clears the
warning, and holds `89.7%` coverage at a half-width of `1.62`.

**What to do.** Leave `conformal_rate` at `"auto"`, its default on a spec
with `embargo` or `label_clock`. A spec loaded from a dict, JSON, TOML or
saved bank written without the key keeps the fixed `0.05`, so set `"auto"`
there. Or lower `conformal_rate` to about
`0.05 / (1 + 0.1 * g(alpha) * n)` (about `0.05 / (1 + n / 48)` at 90%
coverage).

## Sources

Every theoretical claim on this reference page not derived empirically here comes from:

| reference | topic |
|---|---|
| Belsley, D. A., Kuh, E., and Welsch, R. E. (1980). *Regression Diagnostics*. Wiley. | condition indexes |
| Dickey, D. A., and Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association* 74(366), 427–431. | unit-root test behind `random_walk` |
| Granger, C. W. J., and Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics* 2(2), 111–120. | spurious slopes between independent random walks |
| Kaufman, S., Rosset, S., and Perlich, C. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data* 6(4). | data leakage taxonomy |
| MacKinnon, J. G. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper No. 1227. | 1% finite-sample critical values `tau_c(n)` for `random_walk` |
