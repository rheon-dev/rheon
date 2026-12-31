<!-- kind: reference -->
# Forecasting, kernels, and trees

Fourteen models forecast time series from their own past or a few common factors, or fit nonlinear relationships with kernels, nearest neighbors, incremental decision trees, forests, and rules. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`holt`](#holt--holts-linear-trend) | step | $O(1)$ per target (+ seasonal phases) | decays level (`trend_half_life` decays trend) | refused | fast feature-free level, trend, or Holt-Winters baseline |
| [`ar`](#ar--an-autoregression-on-the-targets-own-past) | solve | $O(d^2)$ per target, $O(d^3)$ solve | decays per-target running sums | sums pooled by block | per-target AR(p) on internal lags plus optional features |
| [`sarima`](#sarima--seasonal-arima-estimated-online) | step | $O(n^2 + L k)$ per target, $O(n^3)$ step | decays conditional likelihood & RPEM (refused beside fixed `params`) | refused | seasonal differencing and moving-average terms (SARIMAX) |
| [`vector_ar`](#vector_ar--a-vector-autoregression-with-granger-tests) | solve | $O((d + k)^2)$ shared, scheduled solve | decays joint running sums | sums pooled by block | coupled series needing VAR(p), Granger tests, or IRFs |
| [`krls`](#krls--online-kernel-regression) | solve | $O(m^2)$ factor, $O(m^2)$ or $O(m^3)$ | decays ALD sums (refused under windows) | exact row or clock window | smooth nonlinear curves or interactions in a few features |
| [`knn_regressor`](#knn_regressor--nearest-neighbors-over-a-window) | solve | $O(W(k + T))$ rows, $O(W k)$ scan | decays each neighbor's weight | exact row or clock window (required) | a local nonlinear estimate that follows the stream as fast as its window turns over |
| [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) | step | leaf observers capped by `max_state_bytes` | refused (weights are importances) | refused | piecewise threshold splits and feature interactions |
| [`amf_regressor`](#amf_regressor--aggregated-mondrian-forest-regression) | step | $O(T \cdot N k)$ nodes (default 64 MiB cap), $O(T \cdot \text{depth} \cdot k)$ | refused (accumulates every row alike) | refused | smooth or interacting nonlinear regression with no split test to tune |
| [`hat_regressor`](#hat_regressor--hoeffding-adaptive-tree-regression) | step | leaf observers and ADWIN detectors capped by `max_state_bytes` | refused (drift detectors forget instead) | refused | nonlinear regression whose relationship changes abruptly |
| [`sgt_regressor`](#sgt_regressor--stochastic-gradient-tree-regression) | step | leaf statistics and quantization bins capped by `max_state_bytes` | refused | refused | nonlinear regression split by a test of the loss itself |
| [`amrules`](#amrules--adaptive-model-rules) | step | rules, their models, ADWIN detectors and bins capped by `max_state_bytes` | refused (drift detectors forget instead) | refused | nonlinear regression read as rules |
| [`arf_regressor`](#arf_regressor--adaptive-random-forest-regression) | step | trees, leaf observers and ADWIN detectors capped by `max_state_bytes` | refused (drift detectors forget instead) | refused | nonlinear regression that changes abruptly, averaged by a forest |
| [`online_bagging_regressor`](#online_bagging_regressor--online-bagging-of-a-regression-model) | step | `n_models` copies of the base, capped by `max_state_bytes` | the base's (`ewridge`, `rls`, `lasso`, `ftrl`, `sgd`, `glm`, `pa`, `huber`, `quantile`, `expectile`, `isotonic`, `krls`); the trees and `amrules` refuse it | refused | a regression model you already use, steadier or following a relation that moves |
| [`dynamic_factor`](#dynamic_factor--a-dynamic-factor-model) | step | $O(nr^2 + m^2)$ shared, $O(nr^3 + m^3)$ per row, $m = r(p+1)$ | decays the EM statistics | refused | many series driven by a few common factors, filtered and smoothed |

### `holt` — Holt's linear trend

*API:* [`rheon.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) — *Rust:* [`holt.rs`](../../crates/rheon-core/src/holt.rs) — *Outputs:* [fields](../OUTPUTS.md#holt)

Holt's linear trend and seasonal Holt-Winters smoothing, extrapolating each target's own level, slope, and optional seasonality.

| property | specification |
|---|---|
| **Use when** | You want a fast feature-free level, trend, or Holt-Winters seasonal baseline to benchmark feature regressions against; use [`ar`](#ar--an-autoregression-on-the-targets-own-past) or [`sarima`](#sarima--seasonal-arima-estimated-online) for autoregressive lags. |
| **Inputs & outputs** | `targets` (refuses `features`) → `pred_<t>`, `resid_<t>`, `coef`, optional `forecast_<h>_<t>` and `forecast_sum_<h>_<t>`. |
| **Cost & state** | $O(1)$ per row per target; constant state (+ 16 B per seasonal phase). |
| **Decay & window** | `half_life` decays level while `trend_half_life` (default 4x) decays trend; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=1`; heuristic starts withhold `below_warm_rows`; multiplicative seasons flag `target_not_positive`. |

Use `holt` as a feature-free baseline that feature-based regressions should beat. Run it beside a regression with `emit_sigma=True` to compare residual spread ([How wide is its error?](../DIAGNOSTICS.md#how-wide-is-its-error)), or compare both specs via [`seqtest`](regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) (`a` and `b`).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt), and output fields in [OUTPUTS.md](../OUTPUTS.md#holt). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features`, which `holt` does not accept.

**Multi-horizon extrapolations (`forecast_spans`).** On plain level/trend fits, `forecast_spans` projects `forecast_<h>_<t> = l + b (s + Δ)` a clock span `Δ` ahead from pre-row state (`Δ = 0` equals `pred_<t>`). Its integral `forecast_sum_<h>_<t> = Δ (l + b (s + Δ/2))` accumulates that line over `[0, Δ]`. Each span is expressed in clock units (rows without a clock, or a duration like `"30d"`). `holt` does not emit horizon variances because analytical exponential-smoothing variance (`statsmodels`' `ETSModel`) assumes evenly spaced, equal-weight rows under fixed gains. Where those assumptions hold, analytical variance matches empirical error variance within `0.7%` at 1–10 steps across `195,000` simulated rows. Arbitrary clocks carry unknown future arrival counts, and `holt` keeps no noise variance state.

#### The update

Each observation updates level `l` and trend `b` using residual `e = y − pred` across elapsed clock `s` since the target's previous observation (accumulating steps capped at `gap_cap` or replaced by `session_gap`). Zero-weight rows and null targets leave `l` and `b` unchanged and carry their elapsed time forward into `s`. A slope measured over the step counts the clock `c = min(s, √3 · trend_half_life / ln 2)`, which is `s` up to 2.5 trend half-lives. Let `W` be the level's accumulated weight, `V` the decayed clock the trend was measured over, and `S0`, `ā`, and `Q` be the weighted line-fit sums (weight, mean age, and age variance). Each row selects the larger of the textbook and line-fit gains:

```math
\begin{aligned}
\lambda_l &= 0.5^{s / \text{half\_life}}, & \lambda_b &= 0.5^{s / \text{trend\_half\_life}} \\
\text{pred} &= l + b\, s, & e &= y - \text{pred} \\
\text{textbook:} \quad g_t &= \frac{w}{\lambda_l W + w}, & W' &= \lambda_l W + w \\
h_t &= \frac{g\, c / s}{\lambda_b V + c}, & V' &= \lambda_b V + c \\
\text{line fit:} \quad S'_0 &= S_0 + w, & \bar{a}' &= \frac{S_0(\bar{a} + s)}{S'_0}, \qquad Q' = Q + \frac{S_0 w (\bar{a} + s)^2}{S'_0} \\
g_f &= w\!\left(\frac{1}{S'_0} + \frac{\bar{a}'^2}{Q'}\right), & h_f &= \frac{w\, \bar{a}'}{Q'} \\
l' &= \text{pred} + g\, e, & g &= \begin{cases} g_f, & \texttt{half\_life=inf} \\ \max(g_f, g_t), & \text{otherwise} \end{cases} \\
b' &= b + h\, e, & h &= \begin{cases} h_f, & \texttt{trend\_half\_life=inf} \\ \max(h_f, h_t), & \text{otherwise} \end{cases}
\end{aligned}
```

**Uneven steps.** The slope the level moved at over a step `s` counts `s`, so once the textbook gains take over, the trend is the level's total move over its total clock, each step's share decayed by its age. A step far shorter than the others measures mostly noise divided by `s`, and moves the trend little. A row's weight counts in how far it moves the level and nowhere else. A row at the last row's clock (`s = 0`) adds its move of the level to the total move and nothing to the clock. While every row so far shares one clock (`V = 0`), there is no slope and `b` stays `0`. On even steps the step cancels and the recursion is the textbook's. In simulations of the wandering level and drifting slope that the half-lives describe, the forecast's error was within 1% of the exact Kalman filter's given the true variances. That held at half-lives of 20 and 50 on even, uniform, lognormal, Poisson, and bursty steps, and on five rows a stamp.

**Very long gaps.** A slope measured over a stretch `s` is the mean slope over it. It differs from the slope at the end of the stretch for two reasons. The slope itself drifted meanwhile, by a variance `q_b · s / 3`, with `q_b` what the drift gathers a clock unit. The level wandered too, which blurs the slope by `q_l / s`. So a longer stretch tells more, up to `s = √(3 q_l / q_b)`, and less past it. For the drift and wandering that any two half-lives describe, that length is at most `√3 / ln 2`, about 2.5, trend half-lives. A slope over a longer step counts that much clock and no more. Counted at its whole step, one gap of 1,000 half-lives would hold the gap's mean slope for ten half-lives after it.

With `trend=False`, the line fit is inactive: `g = g_t` at every half-life and `b = 0`. A target's first observation sets `l = y` and `b = 0` with no prediction. See *The textbook gains*, *The line fit*, and *Which gain a row takes* in the docstring's Notes.

#### Seasons, damping and the starts

Setting `seasonal="add"` or `"mul"` adds a cycle of `seasonal_periods` factors `S` spanning `period` clock units, and `damping_half_life` damps trend extrapolation. `start` selects initialization. `"warm"` uses the adaptive warm-start equations, and `"known"` starts from user-supplied initial states (supporting `forecast_spans` on non-seasonal, undamped fits). `"heuristic"` estimates initial states from the target's first rows (`10` rows, or `5` seasons) as statsmodels' heuristic does, then learns those rows while withholding them as `below_warm_rows` (or `below_min_weight` when `min_weight > 0`). Heuristic initialization aggregates rows in the same bucket by weighted mean. When a clock skips phases (such as Monday–Friday on a 7-day cycle), unvisited phases default to `0` (`"add"`) or `1` (`"mul"`). Any seasonal or damped fit requires `"known"` or `"heuristic"`. A known start is read as the state of a fit that has run for a long time on rows like the ones to come, one clock unit (or season bucket) before the first row. With `T` the clock since then and `A` the decayed weight of the rows learned since, the level's gain is `α = w u / A`, where `u = 1 − 0.5^(T / half_life)`. The trend's is `β = c / (λ_b V + c)`. On even steps equal to the first, at one weight, both are fixed (`α = 1 − λ_l`, `β = 1 − λ_b`). A seasonal value's weight begins, at its phase's first learned row, at the weight one bucket carries at the level's rate, `(A / u)(1 − 0.5^(P / m / half_life))`, over `1 − 0.5^(P / seasonal_half_life)`. Every phase is taken to get the same share of the rows. Every weight times a constant changes no forecast.

A heuristic start estimates states from its buffered opening rows and weights those states accordingly. Its initial states and first forecast match statsmodels' heuristic. After row 1, the level carries only the buffered rows' weight (`u = 1`), the slope's `V` spans at most the buffered clock interval, and each seasonal phase carries at most its buffered visits' weight. Gains therefore start larger than a known start's fixed steady-state gains and settle to the same values over a few half-lives. To match statsmodels' full fixed-gain recursion from those heuristic states, pass them explicitly to `start="known"`.

Steps follow Holt-Winters with phase `p` and carried level `L`:

```math
\begin{aligned}
\phi_s &= \phi \frac{1 - \phi^s}{1 - \phi} \;\; (s \text{ undamped}), & \phi &= 0.5^{1 / \text{damping\_half\_life}} \\
L &= l + \phi_s b, & \text{pred} &= L + S[p] \;\text{ or }\; L \cdot S[p] \\
l' &= \alpha(y - S[p]) + (1 - \alpha) L \;\;(\text{add}), & l' &= \alpha \frac{y}{S[p]} + (1 - \alpha) L \;\;(\text{mul}) \\
b' &= \beta (l' - l)\frac{\phi^s}{\phi_s} + (1 - \beta)\phi^s b \\
S'[p] &= \gamma(y - L) + (1 - \gamma) S[p] \;\;(\text{add}), & S'[p] &= \gamma \frac{y}{L} + (1 - \gamma) S[p] \;\;(\text{mul})
\end{aligned}
```

Here `γ = w / (λ_g W_p + w)`, where `W_p` is the phase's weight and `λ_g = 0.5^(Δ/seasonal_half_life)` its decay over the clock `Δ` since phase `p` was last learned (one full period on evenly spaced rows). At one row of weight 1 a bucket under a known start it is the fixed `1 − λ_g`. On unit-weighted row clocks, this recursion under `start="known"` reproduces statsmodels' `ExponentialSmoothing` operation for operation, matching it to the bit on Linux x86-64.

Phase index `⌊m·(c − c₀)/P⌋ mod m` reads raw clock values `c` relative to first clock `c₀` (exact integer arithmetic on temporal/integer clocks, unaffected by `gap_cap` or `session_gap`). Null targets preserve phase position, and without a clock column, zero-weight rows do not advance phase. Under `"mul"`, any row whose target, new level, or new seasonal factor would be non-positive is predicted without learning and tagged `withheld_reason = "target_not_positive"`. Seasonal factors add `16` bytes per phase per target, and heuristic startup buckets reserve `36` bytes each, checked upfront against `max_state_bytes` (`256 KB` default).

#### Example

**Verify that a feature-based model beats the feature-free `holt` baseline.** Here a drifting trend rides under `2·x`. `ewridge` halves residual spread compared to `holt`, and `seqtest` confirms the improvement at the 5% level by row 18:

```python
import math

import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a wandering trending level plus 2*x and noise (1 row per clock unit).
rng = np.random.default_rng(9)
n = 2_000
t = np.arange(n, dtype=float)
x = rng.standard_normal(n)
level = 0.02 * t + np.cumsum(0.1 * rng.standard_normal(n))
y = level + 2.0 * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": t, "x": x, "y": y}).write_parquet("trend.parquet")

# Run ewridge alongside feature-free holt and test which predicts closer with seqtest.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=20.0, emit_sigma=True)   # emit running residual spread
specs = [
    rp.spec.ewridge("with_x", features=["x"], **common),    # feature slope plus adaptive intercept
    rp.spec.holt("naive", **common),                         # feature-free level-and-trend baseline
    rp.spec.seqtest("gain", targets=["y"], a="with_x", b="naive"),   # anytime-valid comparison test
]
out = pl.scan_parquet("trend.parquet").rheon.fit_predict(specs).collect()
# Report final error spreads and the first row crossing the 5% sequential threshold.
for name in ("with_x", "naive"):
    print(f"{name}: sigma_y at the last row {out[name].struct.field('sigma_y')[-1]:.2f}")
passed = out["gain"].struct.field("log_e_a_y") >= math.log(20)   # 5% anytime-valid evidence threshold
print(f"with_x predicts closer at the 5% level from row {passed.arg_true()[0]}")
```

```text
with_x: sigma_y at the last row 1.14
naive: sigma_y at the last row 2.21
with_x predicts closer at the 5% level from row 18
```

Adding `x` cuts residual spread roughly in half (`1.14` vs `2.21`), and `seqtest` confirms the gain from row `18`.

#### See also

Related models and guides:

- [`seqtest`](regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting): sequential significance testing comparing a regression against `holt`.
- [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression): feature-based regression to benchmark against `holt`.
- [How wide is its error?](../DIAGNOSTICS.md#how-wide-is-its-error): interpreting `sigma` across competing specs.
- [Choose Holt's smoothing](../how-to/choose-holts-smoothing.md): tuning level/trend half-lives and flat baselines.
- [Group on a column made in the query](../how-to/fit-one-model-per-group.md#group-on-a-column-made-in-the-query): fitting independent per-phase baselines by grouping.

#### Notes

**Line-fit gains prevent early-row anchoring.** Plain `1/n` gains pin the trend to row `1`, letting initial noise accumulate as `ln n`. Across 50 seeds (noise `0.5`), drift reached `11` on a flat `40,000`-row stream without decay and `6.3` over `10,000` rows at `half_life=10000`. Line-fit gains held worst-case error to `0.010` and `0.026`, matching exact weighted least squares.

**Reference parity.** With decay off, `holt` equals statsmodels' `WLS` on `(1, t)` to `1e-15` under any clock and weights. With finite half-lives and `start="warm"`, gains converge to statsmodels' fixed `Holt` gains within a few half-lives (from row `745` at half-lives `6` and `25`), matching statsmodels' `Holt` to `1e-12` from row `1,000` onward. Under `start="known"` on unit-weighted row clocks, the full recursion matches statsmodels' `ExponentialSmoothing` to the bit; under `start="heuristic"`, initial states and the first forecast match statsmodels while later rows adapt from the buffered rows' weight.

### `ar` — an autoregression on the target's own past

*API:* [`rheon.spec.ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) — *Rust:* [`ar.rs`](../../crates/rheon-core/src/ar.rs) — *Outputs:* [fields](../OUTPUTS.md#ar)

Per-target autoregression (`AR(p)`) regressing each target on its own recent values and optional exogenous features via exponentially weighted least squares.

| property | specification |
|---|---|
| **Use when** | Each target depends on its own recent lags plus optional exogenous features without materializing lag columns; use [`vector_ar`](#vector_ar--a-vector-autoregression-with-granger-tests) for coupled cross-series lags. |
| **Inputs & outputs** | `targets`, optional `features`, `lags` → `pred_<t>`, `resid_<t>`, `coef`, optional `order` (`select`). |
| **Cost & state** | $O(d^2)$ update + $O(d^3)$ solve per target ($d = \text{lags} + e$); $O(d^2)$ sums + lag ring per target. |
| **Decay & window** | `half_life` decays per-target sums (lags count learned rows); supports snapshot-based `window_size`. |
| **Warm-up & gates** | Default `min_weight=0` with `max_error_inflation=sqrt(2)` active; waits until `max(lags)` rows fill and system is PD. |

Use `ar` to predict a series one step ahead from its recent history without materializing lag columns in your query—the model maintains each target's lag buffer internally. With decay off, coefficients match statsmodels' `AutoReg` on identical rows. With finite `half_life`, coefficients adapt as dynamics drift. Every target runs an independent series with its own lag buffer and regression fit.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar), and output fields in [OUTPUTS.md](../OUTPUTS.md#ar). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), with `features` optional.

#### The update

For lags `ℓ_1 < … < ℓ_q`, row `t` builds design vector `z_t = (y_{t−ℓ_1}, …, y_{t−ℓ_q}, x_t)` from the target's most recent learned values. Letting `W_y` be the target's learned weight and `S`, `r` its centered running means of `z zᵀ` and `z·y`:

```math
\begin{aligned}
\text{pred}_t &= c + \beta^\top z_t && \text{(from the pre-row fit)} \\
W'_y &= \lambda W_y + w && \text{(learned row of the target only)} \\
S' &= \frac{\lambda W_y S + w\, z z^\top}{W'_y}, & r' &= \frac{\lambda W_y r + w\, z\, y}{W'_y} \\
\beta &= (S + \text{ridge} \cdot I)^{-1} r, & c &= \bar{y} - \beta^\top \bar{z} && \text{(after every learned row)}
\end{aligned}
```

A row counts as learned for a target only when `w > 0` and that target is non-null. Each learned row enters the lag buffer and updates `S` and `r` once `max(lags)` prior learned values exist. Zero-weight rows and null targets do not enter the lag buffer. Lags count learned rows (not clock units), and any session change or gap exceeding `gap_cap` clears the lag buffer while preserving fitted coefficients. Predictions start once `S + ridge·I` is positive definite with every Cholesky pivot above `1e-10` of its diagonal, so `min_weight` defaults to `0`.

#### Example

**Recover an `AR(2)` process directly from the raw series.** Here `y` follows `2 + 0.6·y₋₁ − 0.3·y₋₂` plus unit normal noise:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate AR(2): y_t = 2 + 0.6*y_{t-1} - 0.3*y_{t-2} + noise (1 row per clock unit).
rng = np.random.default_rng(3)
y = [5.0, 5.0]
for e in rng.standard_normal(20_000):
    y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
pl.DataFrame({"y": y}).write_parquet("series.parquet")

# Fit two internal lags plus an intercept with no decay.
bank = rp.ModelBank([rp.spec.ar("a", targets=["y"], lags=2, half_life=float("inf"))])
bank.fit(pl.scan_parquet("series.parquet"))
for row in bank.coef().iter_rows(named=True):
    print(f"{row['term']}: {row['coef']:.3f}")
```

```text
intercept: 2.022
lag1: 0.603
lag2: -0.309
```

After 20,000 rows, the estimates sit within sampling error of `(2, 0.6, −0.3)`.

**Supply trends and seasonal cycles as exogenous `features`.** `ar` intentionally omits built-in `trend` and `seasonal` flags because `gap_cap` shortens long gaps inside the model, which would drift an internal phase counter. Compute trend and cyclical features directly from the raw clock column in your query and pass them in `features`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate hourly series: 10 + 0.001*t + 2*sin(2*pi*t/24) + AR(1) noise (phi = 0.6).
rng = np.random.default_rng(5)
n = 24 * 400
t = np.arange(n, dtype=float)
e = np.zeros(n)
for i in range(1, n):
    e[i] = 0.6 * e[i - 1] + rng.standard_normal()
y = 10.0 + 0.001 * t + 2.0 * np.sin(2 * np.pi * t / 24) + e
pl.DataFrame({"t": t, "y": y}).write_parquet("hourly.parquet")

# Build trend and daily Fourier harmonics from the raw clock column.
phase = 2 * np.pi * pl.col("t") / 24
lf = pl.scan_parquet("hourly.parquet").with_columns(
    trend=pl.col("t"), day_sin=phase.sin(), day_cos=phase.cos()
)
spec = rp.spec.ar(
    "a", targets=["y"], lags=1, features=["trend", "day_sin", "day_cos"],
    clock="t", gap_cap=24.0, half_life=float("inf"),
)
bank = rp.ModelBank([spec])
bank.fit(lf)
for row in bank.coef().iter_rows(named=True):
    print(f"{row['term']}: {row['coef']:.4g}")
```

```text
intercept: 3.983
lag1: 0.6042
trend: 0.0003951
day_sin: 0.8368
day_cos: 0.3044
```

Because `y_{t-1}` absorbs part of the trend and cycle, exogenous slopes reflect filtered effects: `0.001 · (1 − 0.6)` for `trend`, `2 (1 − 0.6 cos(2π/24))` (~`0.84`) for sine, and `2 · 0.6 sin(2π/24)` (~`0.31`) for cosine.

#### See also

Related models:

- [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression): least squares over custom cross-column lags built in a query.
- [`holt`](#holt--holts-linear-trend): exponential smoothing of level, trend, and seasonality without autoregressive lags.
- [`garch`](volatility-and-distributions.md#garch--how-large-will-the-next-return-be): conditional variance dynamics rather than conditional mean.

#### Notes

**Reference parity.** With decay off, `ar` matches `AutoReg(y, lags, trend="c", exog=x).fit()` within `1e-9` relative error across `5,000` rows (tested for orders 2 to 5 and sparse lags `[1, 2, 12]`), handling null targets like `AutoReg(missing="drop")`. Under finite `half_life`, coefficients match statsmodels' `WLS` weighted by `w·0.5^(age/half_life)` within `1e-9`.

**Online order selection (`select`).** Ordering features before lags makes every smaller order a leading principal submatrix of the maximum-order Gram, so one Cholesky factor yields residuals for every tested order. `select` accepts `"aic"`, `"aicc"`, `"bic"`, or `"hqic"`, each using Kish's effective count $n$ (exact row count without decay). Under `"aicc"`, the Hurvich–Tsai finite-sample correction $n \ln(\text{RSS}) + 2 K n / (n - K - 1)$ counts $K$ as lags, features, intercept (when fitted), plus one for the innovation variance, and excludes any order with $n - K - 1 \le 0$.

**Choosing `"aicc"` under decay.** Prefer `"aicc"` (or `"bic"` when the true order is low) whenever a finite `half_life` is set. Under decay, Kish's effective count stays bounded, so uncorrected `"aic"` under-penalizes higher orders and overfits. With decay off, `select` matches `ar_select_order` (`"aic"`, `"bic"`, `"hqic"`) and `AutoReg.aicc` (`"aicc"`), and under decay it matches per-order `WLS` criteria.

**Coefficient standard errors (`emit_se_coef`).** Under the default `error_inflation_form="bound"`, `se_coef` scales each coefficient's inverse-Gram variance by the deflated noise standard deviation $\sqrt{S}$ rather than the predictive scale $\varepsilon \sqrt{S}$. That avoids leverage inflation on coefficient standard errors during warm-up, while `sigma`, `zscore`, drift detectors, and conformal intervals keep the predictive scale $\varepsilon \sqrt{S}$.

### `sarima` — seasonal ARIMA, estimated online

*API:* [`rheon.spec.sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) — *Rust:* [`sarima.rs`](../../crates/rheon-core/src/sarima.rs) — *Outputs:* [fields](../OUTPUTS.md#sarima)

Online seasonal ARIMA with optional exogenous features (`SARIMAX(order, seasonal_order, trend="n")`), estimating parameters directly on the stream.

| property | specification |
|---|---|
| **Use when** | A series needs exact non-seasonal or seasonal differencing and moving-average error terms (`SARIMAX`); use [`ar`](#ar--an-autoregression-on-the-targets-own-past) for decaying pure autoregression. |
| **Inputs & outputs** | `targets`, optional `features`, `order`, `seasonal_order` → `pred_<t>`, `resid_<t>`, `coef`. |
| **Cost & state** | $O(n^3)$ RPE step per row per target ($n = k + p + q + P + Q$); $O(n^2 + L k)$ state (+ startup buffer). |
| **Decay & window** | `half_life` or `lam` where the parameters are estimated (a weighted likelihood, recursive prediction error under exponential decay); without one, every learned row weighs equally. Refuses a decay beside `params`, and `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; buffers startup until MLE clears `max_se`, emitting `below_warm_rows`, `not_identified`, `not_converged`, `on_bound`, or `above_max_state_bytes`. Under a decay the same gate is read before every report, withholding `not_identified` or `on_bound` while the steps go on. |

Use `sarima` to predict a series one step ahead when moving-average terms or seasonal differencing are essential—such as hourly load with a daily cycle or weekly counts. The model performs exact differencing and maintains its own lag buffers. Without a `half_life`, every learned row carries equal weight; with one, the estimated parameters follow a series whose dynamics drift, each row weighted by `0.5 ** (age / half_life)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima), and output fields in [OUTPUTS.md](../OUTPUTS.md#sarima). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes). `features` is optional. `half_life` and `lam` are taken where the parameters are estimated, and refused beside `params`, which a decay would not move.

#### The update

**Startup identification and `max_se`.** Let `B` be the backshift operator, `w_t = (1 − B)^d (1 − B^s)^D y_t` the differenced target, and `xw` the differenced features in `φ(B) Φ(B^s) (w_t − xw_tᵀβ) = θ(B) Θ(B^s) e_t`. Each target buffers incoming rows until Kish's count `(Σw)²/Σw²` exceeds the parameter count plus `d + sD`, then maximizes concentrated conditional log-likelihood in `SARIMAX`'s unconstrained parameterization `x`. An initial fit passes only when it converges strictly inside stationarity and invertibility bounds and every standard error stays at or below `max_se` (`0.1`). That bound checks raw standard errors for ARMA parameters, and standardized standard errors for feature coefficients; `σ²`'s is not read.

Two things are held for the features, both in units of the innovations' spread: what a prediction one slot ahead reads of the level they carry, and what the other features leave unknown of each one's coefficient. The level first. Features with a mean, a column of ones above all, set a level `mᵀβ` at their means `m`. Correlated errors tell it slowly, but a prediction reads little of it: the share `g = |A(1)/C(1)|` that the filter of the autoregressive and moving-average polynomials passes, `0.2` on an `AR(1)` at `0.8`. The fit is held to `g · se(mᵀβ)`, which is at most `1/√n` for `n` rows by Kish's count, rather than to the level itself. So a column of ones starts predicting near row `108`, where waiting for the level took `2,775` rows, and the first 100 predictions are within about 2% of the innovations' variance.

Each coefficient is read as the error on a row where its feature alone moves by its root mean square. Two parts are subtracted because a one-slot prediction does not read them at full size: the level's own error (counted once) and what the feature's own rows leave of its coefficient past `1/√n`. What remains is what the other features add. Two features that are nearly equal, or one nearly constant beside a constant, are predicted well for as long as they move together, and are off by hundreds of innovations on the first row where one moves alone. They stay `not_identified`.

Three limits follow. The check is for one slot ahead: across a gap a prediction reads more of the level (at row `108`, 50 slots on, its squared error was 7% above the best forecast's). A constant or slowly changing feature needs `1/max_se²` rows, 100 at the default, and a `half_life` holds about `2.9` half-lives of them, so under a half-life of 35 rows increase `max_se` to `1/√(2.8 · half_life)`. And a feature is measured from 0: beside a constant, subtract its mean if it sits many spreads away.

The feature check catches collinear inputs that identify ARMA polynomials while leaving individual slopes indeterminate. With two features correlated `0.99995`, polynomial standard error hit `0.044` while standardized feature standard error stayed at `3.7` (still `2.1` at `1,233` rows), whereas a `0.5`-correlated pair passed at `366` rows. Rejected initial fits keep buffering and retry whenever Kish's count grows by 50%.

**Online recursive prediction error.** Once accepted, each learned row of weight `w` steps directly in the parameters' own coordinates `par = (β, φ, θ, Φ, Θ)` via Ljung and Söderström's recursive prediction error (`ψ = −∂e/∂par`):

```math
\begin{aligned}
\text{pred}_t &= xw_t^\top \beta - \sum_i A_i z_{t-i} + \sum_j C_j e_{t-j}, & z &= w - xw^\top \beta \\
V' &= f V + w, & a &= \frac{w}{V'} \\
R' &= R + a(\psi \psi^\top - R) \\
\text{cand} &= \text{par} + a\, (R')^{-1} \psi e_t, & \text{par}' &= \text{cand if inside the region, else par} \\
\sigma'^2 &= \sigma^2 + a(e_t^2 - \sigma^2)
\end{aligned}
```

Both undecayed and decayed runs step in the parameters' own coordinates and project candidates into the stable region. Any step leaving that region is skipped (`par` stays while `V`, `R`, and `σ²` step). Specifically, moving-average factors must stay invertible so the `1 / C(B)` filters stay bounded, and autoregressive factors must stay stationary when `enforce_stationarity` is on. Near a boundary, unconstrained transform coordinates stretch severely—stepping there threw a decayed AR(1) at `0.99` from `0.97` to `-0.05` in a single row about twice per `10,000` rows under a half-life of `250`, and overshot undecayed near-boundary roots by up to `5` standard errors. In the parameters' own coordinates, a pure autoregression's step is recursive weighted least squares (matching exact weighted least squares at every row). On accepted undecayed steps, each MA (`q > 0`) or seasonal MA (`Q > 0`) block of `R` is rescaled by the exact Levinson–Szegő Fisher-metric congruence `R ← T R Tᵀ`. Here `T = W(θ')⁻¹ W(θ)` reduces to the scalar `√((1 − θ²) / (1 − θ'²))` when `q = 1`. This congruence preserves symmetry, positive definiteness, and exact group composition, preventing early near-boundary MA starts from permanently over-damping the undecayed average. A saved target found outside the invertible region goes back to its start.

Here `f` is the row's decay factor, `0.5 ** (age / half_life)` for its clock step (`1` without a decay). `V` is then the decayed weight of the rows learned, and `a` the row's share of it: Ljung and Söderström's recursive prediction error under exponential decay. Under a decay the start buffers each slot at its decayed weight and maximizes the decayed conditional likelihood `Σ w f(age) e²`; Kish's count of the decayed weights gates it. A started target whose decayed weight falls below the parameter count's worth of rows' weight (as after a long gap) goes back to its start.

**The running gate.** Without a decay the evidence only grows, so the start's gate, read once, stands. Under a decay it can shrink. After a gap the rows that follow are fitted from a handful: the first 20 rows after 12 half-lives measured 55 to 66 times the steady state's excess error. A series that turns to white noise lets an ARMA(1,1)'s factors walk the ridge where they cancel. So before every report the start's checks are read again at the running fit, with Kish's count of the decayed weights. They are a factor on its bound, a standard error past `max_se`, and each factor pair's support (the Wald form of the start's likelihood-ratio test). A failing target is withheld `on_bound` or `not_identified` while its steps go on. The start's check of a one-coefficient factor within two standard errors of its bound is not read again, because the step's projection holds the run inside the region. An AR(1) at 0.99 is withheld `on_bound` on 0.2% of rows at a half-life of 250, where its coefficient reaches the bound's margin, and none at 1,000.

**After a change.** The recursion follows the decayed likelihood but is not its exact maximum for some half-lives after an abrupt change. An ARMA(1,1) moved from `(0.5, 0.4)` to `(-0.3, 0.6)` under a half-life of 300 rows. At 0.5, 1, 2, 4 and 8 half-lives after, it sat 0.5, 1.2, 1.4, 2.9 and 1.3 of the exact decayed fit's standard errors from it. Its predictions over one to two half-lives after were as good as the exact fit's refitted every 25 rows. A path through a ridge where a factor pair cancels (an AR(1) fitted as an ARMA(1,1) whose `phi` changes sign) sat 8 to 38 standard errors off at two half-lives and within 1.3 at eight. `A` and `C` hold the non-leading coefficients of `φ(B)Φ(B^s)` and `θ(B)Θ(B^s)`, and `pred` inverts differencing back to the original level. Zero-weight rows and null targets preserve seasonal lag alignment without changing parameters and predict through cleanly. Before startup acceptance, rows emit `withheld_reason = "below_warm_rows"` while buffering or `"not_identified"` while trial fits remain above `max_se`.

#### Notes

**Reference parity.** Across fifty `3,000`-row seeds of `(1,0,0)(0,0,1,4)`, `(1,0,1)`, and `(0,1,1)`, startup opened between `162` and `366` rows. Final online parameters landed within `0.0093` of statsmodels' `SARIMAX.fit` on every ARMA term and `0.0081` relative on `σ²` (median `0.05`–`0.09` standard errors, worst `0.58` standard errors). Near the boundary (`AR(1) = 0.96`, 20 seeds of `3,000` rows), final parameters landed within `0.0010` (`≤ 0.19` standard errors), and pure autoregressions match exact weighted least squares from their startup prior to machine precision.

**State footprint.** After startup, each target uses `9 (n + 2 + n² + L (6 + 2k))` bytes, with `n = k + p + q + P + Q` and `L = max(p + sP, q + sQ, 1)`. That comes to `1,548` bytes for `(1,1,1)(1,1,1,24)` and `9,324` bytes at `s = 168`. During startup buffering, each buffered row takes `9 (2 + k)` bytes under `max_state_bytes`. A decay adds its setting (25 bytes for a half-life), and each target a forward scale while it buffers (17 bytes). Once started, a target adds the decayed sum of squared weights (12 bytes) and each feature's decayed mean and mean square (18 bytes a feature, and 4 for the list).

### `vector_ar` — a vector autoregression with Granger tests

*API:* [`rheon.spec.vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar) — *Rust:* [`vector_ar.rs`](../../crates/rheon-core/src/vector_ar.rs) — *Outputs:* [fields](../OUTPUTS.md#vector_ar)

Joint vector autoregression (`VAR(p)`) regressing multiple targets on all targets' recent lags and optional exogenous features, with per-row Granger causality tests.

| property | specification |
|---|---|
| **Use when** | Multiple series lead one another and you need joint VAR(p) predictions, online Granger causality tests, or impulse responses; use [`ar`](#ar--an-autoregression-on-the-targets-own-past) when targets evolve independently or have staggered nulls. |
| **Inputs & outputs** | `targets`, optional `features`, `lags`, optional `causality` → `pred_<t>`, `resid_<t>`, `causality<i>_stat`, `causality<i>_p`, `coef`, plus `bank.vector_ar()`. |
| **Cost & state** | $O((kp + e + k)^2)$ shared update + scheduled Cholesky solve; $O((kp + e + k)^2)$ state capped upfront by `max_state_bytes`. |
| **Decay & window** | `half_life` decays joint running sums (lags count learned rows); supports snapshot-based `window_size`. |
| **Warm-up & gates** | Default `min_weight=0` with `max_error_inflation=sqrt(2)` active; waits for `p` lags and PD moments (`not_identified` otherwise). |

Use `vector_ar` when past values of one series help predict another, or to test Granger causality online. Every row emits the declared causality test statistics and p-values, while [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar) exposes impulse responses (with standard errors), variance decompositions (`fevd`), characteristic roots, long-run means, and order-selection criteria. With decay off, coefficients, standard errors, and tests match statsmodels' `VAR(y, exog).fit(p)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar), and output fields in [OUTPUTS.md](../OUTPUTS.md#vector_ar). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), with `features` optional.

#### The update

Row `t` forms design vector `z_t = (x_t, y_{t−1}, …, y_{t−p})` of length `d = e + kp` (`e` features, `k` targets) using the targets' most recent learned values. Because every target equation shares the same inputs, least squares solves all equations from shared centered means `S_zz`, `S_zy`, and `S_yy` (of `z zᵀ`, `z yᵀ`, and `y yᵀ`):

```math
\begin{aligned}
\text{pred}_t &= c + B^\top z_t && \text{(from the pre-row fit)} \\
W'_y &= \lambda W_y + w && \text{(learned row only)} \\
M' &= \frac{\lambda W_y M + w\, v v^\top}{W'_y}, & v &= (z_t, y_t) && (M \text{ holds } S_{zz}, S_{zy}, S_{yy}) \\
B &= (S_{zz} + \text{ridge} \cdot I)^{-1} S_{zy}, & c &= \bar{y} - B^\top \bar{z} && \text{(at each solve)} \\
\text{SSE} &= S_{yy} - S_{zy}^\top B &&&& \text{(residual co-moments)}
\end{aligned}
```

A row counts as learned only when `w > 0` and every target is non-null, entering the lag buffer and advancing `M` once `p` prior learned rows exist. Zero-weight rows and rows with any null target skip lag steps (though rows with null targets still emit predictions for all targets). Lags count learned rows rather than clock units, and session changes or gaps beyond `gap_cap` empty the lag buffer while keeping fitted sums. Predictions begin once `S_zz + ridge·I` is positive definite with every Cholesky pivot above `1e-10` of its diagonal (otherwise withheld as `not_identified`). Solves follow `ewridge`'s schedule, reusing one Cholesky factor `S_zz = L Lᵀ` for coefficients, standard errors, and causality tests. With Kish count `n = W_y² / Σw²`, `df = n − (d+1)`, and `Σ_u = SSE·n/df`, testing lag columns `R` of series `J` in equations `E` computes the Wald statistic without a restricted fit:

```math
\lambda_{\text{Wald}} = \text{df} \cdot \mathop{\mathrm{tr}}\nolimits\!\bigl(\text{SSE}_E^{-1}\, \beta^\top G^{-1} \beta\bigr), \qquad G = \bigl(S_{zz}^{-1}\bigr)_{RR}, \quad \beta = B[R, E]
```

#### Example

**Detect directed lead-lag structure with online Granger causality and impulse responses.** Here `a` drives `b` at lag 1 while `b` has no effect on `a`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate coupled series: a_t = 0.5*a_{t-1} + e, b_t = 0.3*b_{t-1} + 0.4*a_{t-1} + e.
rng = np.random.default_rng(4)
a, b = [0.0], [0.0]
for _ in range(5_000):
    a.append(0.5 * a[-1] + rng.standard_normal())
    b.append(0.3 * b[-1] + 0.4 * a[-2] + rng.standard_normal())
df = pl.DataFrame({"a": a, "b": b})

# Fit VAR(2) with Granger causality tests in both directions and no decay.
spec = rp.spec.vector_ar(
    "v", targets=["a", "b"], lags=2, half_life=float("inf"),
    causality=[{"caused": "b", "causing": "a"}, {"caused": "a", "causing": "b"}],
)
bank = rp.ModelBank([spec])

# Inspect final Granger p-values and b's 2-step impulse response to a unit shock in a.
last = bank.fit_predict(df)["v"][-1]
print(f"a -> b: p = {last['causality0_p']:.0e}")
print(f"b -> a: p = {last['causality1_p']:.2f}")
irf = bank.vector_ar(table="irf", steps=2).filter(response="b", impulse="a")
print([(p, round(v, 2)) for p, v in irf.select("period", "value").rows()])
```

```text
a -> b: p = 1e-190
b -> a: p = 0.98
[(0, 0.0), (1, 0.38), (2, 0.32)]
```

The test of `a -> b` rejects decisively (`p = 1e-190`) while `b -> a` does not (`p = 0.98`). A unit shock to `a` moves `b` by `~0.4` at step 1 and `0.4 (0.5 + 0.3)` (`0.32`) at step 2.

#### See also

Related models:

- [`ar`](#ar--an-autoregression-on-the-targets-own-past): independent per-target autoregressions.
- [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression): least squares on custom lag columns built in a query.

#### Notes

**Choosing between `ar` and `vector_ar`.** Use `ar` when targets evolve independently, go null on different rows (each target keeps its own lag buffer), or number in the dozens: per-row work is `k (p + e)²`. Use `vector_ar` for cross-series lead-lag effects, Granger tests, impulse responses, or variance decompositions when targets arrive together. Its per-row work is `(kp + e + k)²` on shared running means, and any missing target skips learning. With one target and no features, both produce identical fits to rounding.

**Reference parity and `"aicc"` selection.** With decay off, `vector_ar` matches statsmodels' `VAR(y, exog).fit(p).params` within `1e-12`, standard errors (`bse`) within `1e-11`, and `select_order` criteria (`"aic"`, `"bic"`, `"hqic"`, `"fpe"`) within `1e-13`. Both `test_causality` and `grangercausalitytests` match within `1e-11` (p-values `1e-10`), and impulse responses, their standard errors, and `fevd` match within `1e-10`. Under finite `half_life`, coefficients match per-equation statsmodels `WLS` weighted by `w·0.5^(age/half_life)` within `1e-11`.

`"aicc"` applies the Bedrick–Tsai finite-sample multivariate correction (reducing identically to Hurvich–Tsai at one target) and excludes orders with `n − m − k − 1 ≤ 0`, where `m` is the number of parameters per equation and `k` is the target count. It appears alongside the other criteria in `bank.vector_ar(table="order")`. Prefer `"aicc"` (or `"bic"` when the true order is low) whenever a finite `half_life` is set, because Kish's effective sample size stays bounded under decay and uncorrected `"aic"` overfits.

**Test calibration under decay.** Covariance uses Kish's effective count in `(S_zz⁻¹/n) ⊗ Σ_u` (matching statsmodels without decay). Across `1,000` independent 2-series `VAR(1)` null streams (`2,000` rows), the 5% F test rejected `4.4%` at `λ = 0.99` (~`199` effective rows) and `3.6%` at `λ = 0.95` (~`39`). The test holds its nominal size once memory covers a few hundred rows, and stays slightly conservative below that.

**Fixed state bounds.** State holds lag buffers (`8kp` bytes), running means across `d + k + 1` dimensions, and the latest solve. Spec validation checks the byte budget with overflow-safe checked arithmetic and fallible reservations before allocating lag buffers or the Gram matrix, refusing any configuration past `max_state_bytes` (default `256 KiB`, up to `max_total_bytes`) or addressable memory. The default `256 KiB` fits up to `41` lags of `2` targets, `15` of `5`, or `7` of `10`.

### `krls` — online kernel regression

*API:* [`rheon.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) — *Rust:* [`krls.rs`](../../crates/rheon-core/src/krls.rs) — *Outputs:* [fields](../OUTPUTS.md#krls)

Online kernel ridge regression (KRLS) fitting smooth nonlinear functions of multiple features in a reproducing kernel Hilbert space.

| property | specification |
|---|---|
| **Use when** | Targets follow smooth nonlinear functions or interactions across several features suited to RBF, Laplacian, or polynomial kernels; use [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) for sharp threshold splits. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, optional `n_atoms` (`emit_n_atoms=True`; no `coef`). |
| **Cost & state** | $O(m^2)$ Givens update without decay or sliding window ($O(m^3)$ decayed ALD); $O(m^2 + m(k + T))$ state capped by `max_state_bytes`. |
| **Decay & window** | `half_life` decays ALD dictionary sums (refused under windows); supports exact `window_rows` and `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; withholds `not_identified` while feature scales warm up (when `gamma` is unset), before first learned row, or on empty window, and `ill_conditioned` past conditioning limit. |

Use `krls` when targets depend smoothly and nonlinearly on feature combinations (curves, radial effects, or interactions) that linear regressions leave in residuals. Supported kernels are `"rbf"` (default, `exp(-gamma * ||x - y||²)`), `"laplacian"` (`exp(-gamma * ||x - y||_1)`), `"poly"` (`(gamma * x'y + coef0) ** degree`), and `"linear"` (`x'y`). With `gamma` left unset on a non-linear kernel, `krls` uses `gamma = 1 / len(features)` on per-feature standardized coordinates scaled by frozen robust spread $s_j$ (and centered at the frozen median $c_j$ for `"poly"`) so mixed feature units do not collapse the kernel. Passing an explicit positive `gamma` acts in the features' raw units. All targets share one dictionary and kernel factor, so any row with a null target is predicted without learning. `ridge` acts on the sum scale, matching scikit-learn's `KernelRidge(alpha=ridge)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls), and output fields in [OUTPUTS.md](../OUTPUTS.md#krls). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`krls` supports two operating modes:

**ALD dictionary mode** (default without `window_rows` or `window_size`) keeps a dictionary `D = {d_1, ..., d_m}` of up to `max_atoms` rows (`100` default) and Cholesky factor `L_D L_Dᵀ = K_DD`. Each row `x` maps to whitened Nyström coordinates `z = L_D⁻¹ k(D, x)` with squared RKHS projection residual `δ = k(x, x) − ||z||²`. After prediction, if `m < max_atoms` and `δ > max(ald_threshold, 1e-12) · k(x, x)`, `x` joins `D` by extending `L_D` with `[zᵀ, √δ]` (no division by `δ`) and setting `ψ = [z; √δ]`. Otherwise `ψ = z`:

```math
\begin{aligned}
\text{pred} &= b + z^\top \theta && \text{(before learning the row)} \\
S' &= \lambda S + w\, \psi \psi^\top, & c' &= \lambda c + w\, \psi y^\top && \text{(centered when } \texttt{fit\_intercept=True}\text{)} \\
(S' + \text{ridge} \cdot m \cdot I)\,\theta' &= c', & b' &= \bar{y}' - \theta'^\top \bar{\psi}'
\end{aligned}
```

`ridge` counts rows of the stream's own size: `m` is the learned rows' mean weight, `Σ λ^a w / Σ λ^a` with each row counted by its decay since (`λ^a`), or the plain mean over a window's rows. Weights times any constant therefore give the same fit, and at weights of 0 and 1 `m` is exactly 1. Under decay the ridge is added at each solve. Without decay the factor keeps the ridge at the mean it was last sized at. It re-sizes it (`m` rank-1 changes, or a window's fresh factor) only when the ridge it holds is off the one due by more than `0.001` of the prediction's standard error.

With decay off (`half_life=inf`, default), the Cholesky factor of `S + ridge·m·I` (and its centered form under `fit_intercept=True`) advances in `O(m²)` per row via orthogonal Givens rotations. With finite decay (`half_life` or `lam < 1`), `S` and `c` decay multiplicatively and refactor in `O(m³/3)`.

**Sliding-window mode** (`window_rows` or `window_size`, decay off) retains active positive-weight rows and maintains `L_W L_Wᵀ = K_WW + ridge · m · diag(1 / w)` in `O(W²)` per row. Evicting the oldest row applies a drift-free positive rank-1 Givens step, and appending extends `L_W` by one row. When `fit_intercept=True`, an unpenalized intercept is eliminated exactly via Schur complement on the ones vector (`b = (1ᵀ v_y) / (1ᵀ v_1)`, `α = v_y − v_1 bᵀ`). Under `window_size`, rows expire by clock age according to `closed` (`"right"` or `"both"`), and `predict` checks each query's clock against window expiration without mutating state.

**Per-feature kernel scaling.** When `gamma` is omitted on `"rbf"`, `"laplacian"`, or `"poly"`, `krls` evaluates the kernel with $\gamma = 1 / k$ on standardized coordinates: $(x_j - y_j) / s_j$ for `"rbf"` and `"laplacian"`, and median-centered $(x_j - c_j) / s_j$ for `"poly"`. Rescaling or shifting any subset of features therefore leaves dictionary admission and predictions unchanged. Passing an explicit positive `gamma` skips scale warm-up and acts directly on raw feature units (matching `sklearn.kernel_ridge.KernelRidge(gamma=gamma)`).

**Bounded robust scale freeze.** Drifting the metric after atoms enter the dictionary would break stored Gram factors. Instead, during warm-up each feature keeps compact quantile sketches across up to 16 equal-length dyadic blocks (plus a sketch of consecutive differences), keeping state $O(k)$ regardless of stream length. Once every non-constant feature's combined block-jackknife and serial-dependence uncertainty in $\ln s_j$ falls to `scale_precision` (default `0.25`), `krls` permanently freezes each feature's median $c_j$ and robust spread $s_j$ (derived from the IQR, with a sparse-feature fallback). Constant features beside varying ones freeze with inverse scale `0` so they pass through cleanly without holding the model silent. An all-constant feature matrix remains withheld as `not_identified`. Opening rows before the freeze admit no atoms, enter no window, and withhold predictions as `not_identified`.

**Post-freeze scale drift warning.** After scales freeze, `krls` drops the warming sketches and monitors each active feature with a slow standardized variance tracker. If any feature's tracked variance grows or shrinks past `scale_drift_factor` (default `4.0`, or `float("inf")` to disable the warning) relative to its frozen scale, the bank emits a one-time `ReadinessWarning`.

**Conditioning safeguard.** Every solve checks that the diagonally scaled matrix `H` (window system, or `S + ridge·I` under decay) satisfies `3 m γ_{3m+1} ‖H⁻¹‖₁ < 1`. This matches `ewridge`'s digit-loss ceiling (`3.8e12` at `16` rows, `1.0e11` at `100`), withholding predictions as `ill_conditioned` past it. Dual weights `(y − fit)/ridge` cancel into rounding noise when kernel entries dwarf `ridge`. For example, a linear kernel on features near `1e10` with `ridge=1` drifted `1e4` standard deviations, where scikit-learn's least-squares fallback succeeds on some streams and misses by a standard deviation on numerically indistinguishable ones. Unscaled features under `"linear"` or `"poly"` kernels are the usual cause: standardize features, increase `ridge`, or use `rls` or `ewridge` for linear fits. Small `ridge` values on well-conditioned matrices pass freely. Most windows certify in `m` operations via `ridge`, while borderline cases estimate `‖H⁻¹‖₁` from the factor via Hager's method. In ALD mode, admission residuals must clear floating-point roundoff (unaffected at default `ald_threshold`).

**State footprint and throughput.** ALD stores `m(m + 1) + m·k + 2m·T` floats (plus `2m + 3T` with `fit_intercept=True`), and `window_rows` stores `W(W + 1)/2 + W·(k + 2T + 1) + 2T` floats. Both validate upfront against `max_state_bytes` (`256 KB` default, at most `max_total_bytes`). `window_size` adds `32` bytes per row for exact timestamps and checks the cap on arrival, warning once past half capacity and refusing chunks before exceeding it. Measured on an Apple M4 Pro (arm64 release build, one target, load average `6`–`7`, 2026-11-27):

| mode | settings | µs a row | state |
|---|---|---:|---:|
| ALD, no decay | `k=5`, `max_atoms=50` | 2.12 | 24.3 KB |
| ALD, no decay | `k=5`, `max_atoms=100` | 6.67 | 86.8 KB |
| ALD, no decay | `k=20`, `max_atoms=100` | 6.91 | 98.5 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=50` | 12.0 | 24.3 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=100` | 83.3 | 86.8 KB |
| `window_rows=50` | `k=5` | 3.94 | 13.9 KB |
| `window_rows=100` | `k=5` | 12.6 | 46.6 KB |

**Reference parity.** Across a 50-seed grid spanning all four kernels, varying weights, and both intercept settings, uncapped ALD matches `KernelRidge(alpha=ridge·m)` to `1.3e-15` and decayed ALD matches arrival-whitened `Ridge` to `8.7e-16`. Well-conditioned sliding windows match `KernelRidge` to `6.4e-16` (`fit_intercept=False`) and Nyström + `Ridge` to `2.3e-14` (`fit_intercept=True`). Capped ALD (`max_atoms=50`) stays within `1.7%` of offline `KernelRidge` held-out MSE at worst.

### `knn_regressor` — nearest neighbors over a window

*API:* [`rheon.spec.knn_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_regressor) — *Rust:* [`knn/regressor.rs`](../../crates/rheon-core/src/knn/regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#knn_regressor)

k nearest neighbors regression over a window of learned rows: each target is the weighted mean of its `n_neighbors` nearest rows in the window, or the radial basis interpolant through them.

| property | specification |
|---|---|
| **Use when** | The target is a local, nonlinear function of a few features and the relationship moves, so the estimate should follow the last `W` rows; use [`krls`](#krls--online-kernel-regression) for a smooth fit of every row, or a tree for sharp splits. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>` (no `coef`). |
| **Cost & state** | A row scans the window, $O(W k)$, and selects each target's neighbors in $O(W)$; the RBF adds a dense solve of `n_neighbors` plus its polynomial terms. The state is the window's rows, $8(k + T + 1)$ bytes each, and a 32-byte stamp each under `window_size`, within `max_state_bytes` (256 KB by default). |
| **Decay & window** | `window_rows` or `window_size` is required. A `half_life` multiplies each neighbor's weight by its decay; by default every row in the window weighs alike. |
| **Warm-up & gates** | Default `min_weight=0`; a target with fewer than `n_neighbors` rows in the window withholds `below_warm_rows`, and an RBF system with no single solution `not_identified`. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.knn_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#knn_regressor). Its parameter names are scikit-learn's `KNeighborsRegressor`'s and, for the RBF, scipy's `RBFInterpolator`'s.

#### The update

For the row's features $x$, the window's learned rows $(x_i, y_i, w_i)$ of age $a_i$, and each feature's scale $s_j$, the window's own weighted standard deviation read at the row unless `scale` gives one:

```math
\begin{aligned}
\omega_i &= w_i\, 2^{-a_i / h}, \qquad d_i = \Big(\sum_j \big((x_j - x_{ij}) / s_j\big)^2\Big)^{1/2} \\
\text{pred}_t &= \frac{\sum_{i \in N_t} \omega_i v_i\, y_{it}}{\sum_{i \in N_t} \omega_i v_i}
\end{aligned}
```

with $N_t$ the `n_neighbors` rows of least $d_i$ where target $t$ is present, ties to the row earlier in the window, and $v_i = 1$, or $1/d_i$ under `weights="distance"` (a neighbor at distance 0 then takes the whole estimate). `metric="manhattan"` sums $|x_j - x_{ij}| / s_j$ instead. Scaling by the window's own spread keeps a feature in large units from deciding the neighbors alone, and is read at each row, so it moves with the window.

Under `aggregation="rbf"` the estimate is scipy's `RBFInterpolator(neighbors=n_neighbors)` on the scaled features: with $z = x / s$, $\varphi$ the kernel and $p_l$ the monomials up to `degree` of the neighbors' features centered on their midrange and divided by their half range,

```math
\begin{bmatrix} K + \mathop{\mathrm{diag}}\nolimits(\lambda) & P \\ P^\top & 0 \end{bmatrix} \begin{bmatrix} c \\ b \end{bmatrix} = \begin{bmatrix} y \\ 0 \end{bmatrix}, \qquad K_{ik} = \varphi(\epsilon \lVert z_i - z_k \rVert), \qquad \lambda_i = \text{smoothing} \cdot \bar\omega / \omega_i
```

and $\text{pred}_t = \sum_i c_i \varphi(\epsilon \lVert z - z_i \rVert) + \sum_l b_l p_l(z)$: a row of more weight is held closer.

A row of weight 0, or whose targets are all null, is predicted without teaching anything; a row with some targets null takes its slot and is a neighbor only of the targets it has. Under `label_clock` a row learned late sits in the window at its own time.

#### Notes

**Against third-party libraries.** Each row's estimate matches scikit-learn's `KNeighborsRegressor` fitted on the window's rows to `4.5e-14` relative (uniform: to the bit), river 0.26.1's `KNNRegressor` over a `LazySearch` of the same rows, row for row, to `1.7e-15`, and scipy's `RBFInterpolator(neighbors=k)` over five kernels to `1.3e-12`.

**Speed and state.** Measured on an Apple M4 Pro (arm64, the dev-wheel build, one target, ten features, load average under `5`, 2026-12-19):

| settings | µs a row | state (KiB) |
|---|---:|---:|
| `window_rows=500`, 5 neighbors | 6.6 | 55.7 |
| `window_rows=2000`, 5 neighbors | 25.4 | 214 |
| `window_size` holding 2000 rows | 25.7 | 261 |
| `window_rows=2000`, RBF through 16 neighbors | 31.5 | 214 |

Each row scans the window, in proportion to its rows times its features: first for the window's scales (each feature's weighted mean and spread), then for the distances. Given `scale`, the first scan goes, and `window_rows=2000` takes 8.2 µs a row. State is the bank's saved bytes.

### `hoeffding_tree_regressor` — incremental regression tree

*API:* [`rheon.spec.hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor) — *Rust:* [`hoeffding_tree_regressor.rs`](../../crates/rheon-core/src/hoeffding_tree_regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#hoeffding_tree_regressor)

Incremental FIMT regression tree—one independent tree per target—growing splits via bounded quantization observers inside a fixed per-group byte cap. Its leaves predict their mean, a linear model, or whichever of the two has erred less (the default), and can give each row an interval from the leaf's own residuals.

| property | specification |
|---|---|
| **Use when** | Targets have piecewise threshold splits and feature interactions missed by linear fits; use [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression) for linear trends or [`krls`](#krls--online-kernel-regression) for smooth curves. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `leaf_lo_<t>`, `leaf_hi_<t>` under `leaf_interval`, and `n_replaced_<t>` under `emit_n_replaced=True` (one independent tree per target; no `coef`). |
| **Cost & state** | $O(\text{depth} + k)$ routing and observer update; active leaf observers bounded by `max_state_bytes` (default 256 KB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size` (a weight is an importance: Kish's $W^2/\sum w^2$ is a split's evidence); `alternate_share` adapts to a change of concept by replacing a subtree whose error rose. |
| **Warm-up & gates** | Default `min_weight=0`; splits every `grace_period` effective rows ($W^2 / \sum w^2$) under Hoeffding bound and Bonferroni `merit_preprune`. |

Use `hoeffding_tree_regressor` when targets depend nonlinearly on features or feature interactions missed by linear fits. Each tree routes rows through axis-aligned splits and predicts from the reached leaf: its weighted target mean, a linear model fitted on that leaf's rows, or by default whichever of the two has erred less on them. A target that is linear within each region then needs one leaf a region rather than a staircase of them. Prefer [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression) for linear relationships and [`isotonic`](regression.md#isotonic--a-monotone-function-of-one-feature) for monotone curves in one feature.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#hoeffding_tree_regressor). It refuses exponential decay (`half_life`, `lam`, `min_settled_frac`) and hard windows.

**What a weight means to a split.** Under the default `merit_preprune = True` a weight is an importance, not a count. The evidence a cut's rows give is Kish's effective sample size $`n = W^2 / \sum w^2`$, with $`W = \sum w`$. Hoeffding's inequality for a weighted mean of bounded terms, $`\sum w_i Z_i / \sum w_i`$, has exponent $`2 n \varepsilon^2 / R^2`$ at exactly that $`n`$. So a row of weight 100 is one row of evidence, not a hundred, and multiplying every weight by a constant moves no split. On pure noise at weight 100, river's frequency reading splits every seed of twenty and this one none. At unit weights $`n`$ is the row count, and the tree is the one frequency weights grow, to the bit. Each slot keeps its rows' $`\sum w^2`$ beside its weight, because a cut's side is a union of slots and its $`n`$ needs the slots' own sums. Where weights move with a feature (a decayed stream whose feature trends with time, or importance weights $`e^{3x}`$), one ratio per leaf put in their place is off by a factor of 4 to 7. `grace_period` reads the leaf observers' Kish $`n`$ as well, and linear leaves normalize steps and ridge penalties by each leaf's running mean single-row weight $`m`$, so rescaling every weight by a positive constant leaves split attempts, leaf scales, and linear leaf predictions invariant. Under `merit_preprune = False` the tree reads weights as river's counts ($`n = W`$, variance $`S / (W - 1)`$), for parity with river.

#### The update

**Routing and adaptive quantization observers.** Each target maintains its own tree. On arrival, each tree routes the row from the root (`x[f] <= threshold` goes left) to a leaf and emits that leaf's pre-row prediction. When `w > 0` and the target is non-null, the leaf updates target statistics `(W, mean, S, W2)`. If active, the leaf updates one bounded quantization observer per feature: bucket index `floor(x / radius_f)`, up to `max_slots` buckets per feature, with each bucket keeping `(W, mean, S)` of its targets and $W_2 = \sum w^2$. Any overflow bucket folds into the nearest existing one.

Under the default `radius=None` (identical to `radius="auto"`), each feature's bucket width adapts to `(8 / max_slots) * s_f`, snapping to a power of two. Here `s_f = (q84 - q16) / 2` is the weighted inter-quantile half-range between the $\Phi(-1)$ and $\Phi(+1)$ quantiles of the buckets, which matches the standard deviation on a Gaussian (`0.25 * sd_f` at `max_slots = 32`) while resisting isolated early outliers. Before a leaf's first split attempt, each observer keeps exact distinct points up to `max_slots`, coarsens onto nested power-of-two grids on overflow, and freezes `radius_f` at that attempt. When all observed values fit as exact distinct points within `max_slots`, the frozen radius is capped at the largest power of two not exceeding the smallest positive gap between adjacent values, so discrete or ordinal levels stay separate. Child leaves inherit `(8 / max_slots) * s` of their side of the parent's buckets, and constant features stay un-scored until they vary. Multiplying any feature by a power of two leaves the grown tree and predictions the same to the bit. Passing an explicit positive float `radius` fixes an absolute bucket width for every feature.

**Incremental split schedule and Hoeffding bound.** Split attempts fire whenever the incremental Kish effective size since the last attempt, $(W_{\text{obs}} - W_{\text{at}})^2 / (W_{2,\text{obs}} - W_{2,\text{at}})$, reaches `grace_period` (or raw learned weight when `merit_preprune=False`). The Hoeffding bound reads the whole leaf's observed Kish size $n_{\text{obs}} = W_{\text{obs}}^2 / W_{2,\text{obs}}$. Each observer tests midpoints between adjacent sorted buckets by variance reduction over `{slots <= i - 1} | {slots >= i}`:

```math
\begin{aligned}
\text{VR} &= \mathop{\mathrm{var}}\nolimits(S_{\text{obs}}) - \frac{W_l}{W_{\text{obs}}}\mathop{\mathrm{var}}\nolimits(S_l) - \frac{W_r}{W_{\text{obs}}}\mathop{\mathrm{var}}\nolimits(S_r) && \bigl(0 \text{ if } n_l < \text{min\_child\_weight} \text{ or } n_r < \text{min\_child\_weight}\bigr) \\
\mathop{\mathrm{var}}\nolimits &= \frac{S}{W - W_2 / W}, \qquad n = \frac{W^2}{W_2} \\
\varepsilon &= \sqrt{\frac{\ln(1 / \delta)}{2 n_{\text{obs}}}} \\
\text{split when} &\quad \text{VR}(\text{best}) > 0 \;\text{ and }\; \left(\frac{\text{VR}(\text{second})}{\text{VR}(\text{best})} < 1 - \varepsilon \;\text{ or }\; \varepsilon < \tau\right)
\end{aligned}
```

Here $S / (W - W_2 / W)$ is the variance unbiased for importance weights (`numpy.cov(aweights=...)`), reducing to $S / (W - 1)$ at unit weights. Under the default `merit_preprune=True`, proposed splits must clear a Bonferroni-adjusted two-sample $t$-test at level `delta` across evaluated cuts so pure noise does not trigger splits, counting each side by its Kish size $n$:

```math
t^2 = \frac{n_l n_r}{n_l + n_r} \frac{(\bar y_l - \bar y_r)^2}{s_p^2}, \qquad s_p^2 = \frac{S_l n_l / W_l + S_r n_r / W_r}{n_l + n_r - 2}, \qquad \text{df} = n_l + n_r - 2
```

Setting `merit_preprune=False` reproduces classic FIMT-DD (Ikonomovska, Gama, and Dzeroski 2011) and river, where the tie-break `eps < tau` eventually splits pure noise. Because any greedy one-step test examines single-feature cuts, pure parity interactions like `y = sign(x0) sign(x1)` look identical to noise at the root and will not split under `merit_preprune=True`. Set `merit_preprune=False` if the root must force an initial tie-break split so children can uncover the interaction. All transcendentals run through pure-Rust `libm` so splits and saved states match across platforms.

#### Leaf models

`leaf_prediction` takes river's three modes and defaults to `"adaptive"`. `"mean"` serves the leaf's weighted target mean $\mu_L$, and `"model"` serves the leaf's linear model $\hat y$ (falling back to the mean until the model has learned a row). `"adaptive"` tracks faded squared errors of both the mean and the linear model on each row before learning it, serving whichever has erred less:

```math
e_{\text{mean}} \leftarrow \rho\, e_{\text{mean}} + w (y - \mu_L)^2, \qquad e_{\text{model}} \leftarrow \rho\, e_{\text{model}} + w (y - \hat y)^2, \qquad \rho = \texttt{leaf\_selector\_decay}
```

**Perceptron leaves (`leaf_model="perceptron"`, default).** Each row takes one $`O(k)`$ implicit (proximal) gradient step on features and targets standardized by the leaf's running weighted means and spreads (`leaf_standardize=True`, variance denominator $`W_L - m_L`$ where $`m_L`$ is the leaf's running mean single-row weight, equal to 1 at unit weights). With standardized features $`z`$, normalized weight $`\tilde w = w / m_L`$, and $`\eta = \texttt{leaf\_learning\_rate}`$, the step sets $`a = 2\eta \tilde w / (1 + 2\eta \tilde w (1 + \lVert z \rVert^2))`$, $`b \leftarrow b + a (y - \hat y)`$, and $`\beta \leftarrow (\beta + a (y - \hat y) z) / (1 + 2 \eta\, \texttt{leaf\_l2})`$. A row far from the leaf's targets also widens the spread its step is read in. There $`a`$ is cut so that the step alone would carry the prediction at the row to the row's target and no further. The row moves the means and spreads as well, so the next prediction lands near the target, not on it. The error a wild target leaves is then in proportion to it, not to its square. The leaf still learns such a target, and after a lasting jump of many spreads it can take more rows to come back than an uncut step would. Because the step is implicit, no learning rate makes it diverge, and shifting or rescaling any feature or target, or rescaling every weight by a positive constant, leaves predictions unchanged. Setting `leaf_standardize=False` takes river's `LinearRegression` SGD step on raw values using $`\tilde w = w / m_L`$ instead.

**Ridge leaves (`leaf_model="ridge"`).** Each row solves the leaf's exact weighted ridge fit in $`O(k^2)`$ from the leaf's weighted covariances: $`(C_{xx} + (\lambda / (W_L / m_L)) I)\,\beta = C_{xy} + (\lambda / (W_L / m_L))\,\beta_{\text{parent}}`$, with $`\lambda = \texttt{leaf\_ridge}`$ and leaf mean single-row weight $`m_L`$. At a split, each child starts from its parent's model and selector errors. A ridge child uses its parent's fit only as the prior its penalty shrinks toward, so rows from the sibling branch never enter its fit. Each leaf's model counts inside `max_state_bytes`: $`80 + 24k`$ bytes for a standardized perceptron, $`64 + 8k`$ unstandardized, and $`72 + 32k + 4k(k + 1)`$ for ridge. The cap leaves out 8 bytes a leaf, its mean row weight, which a saved state holds only where it is not 1: counted, they would give a stream of weights 1 another tree than the same stream in another unit. They are at most 3.6% of what is counted for a default leaf at 3 features, and 5.6% for the smallest leaf there is (one feature, unstandardized).

**When linear leaves help.** On a target linear within each region, linear leaves need one leaf per region where mean leaves need a staircase. On a target constant between splits, `"adaptive"` serves the mean. On arm64 at 5, 10, and 20 features, the adaptive perceptron leaf took 1.5, 1.7, and 1.85 times the mean leaf's per-row time, and its state used 17%, 11%, and 6.5% more bytes.

#### Leaf intervals

`leaf_interval` (a coverage in `(0, 1)`, or an ascending list of coverages) emits `leaf_lo_<t>` and `leaf_hi_<t>` (`leaf_lo_c<lvl>_<t>` and `leaf_hi_c<lvl>_<t>` for a list). `leaf_interval_kind` selects how each bound is built:

- **`"quantile"` (default):** Each leaf keeps a DDSketch of at most `leaf_max_bins` buckets (default `128`) of its out-of-sample residuals within `leaf_relative_accuracy` (default `None`, resolving to `0.02`). When a leaf reaches `leaf_max_bins`, buckets strictly outside the requested `leaf_interval` quantile band (extreme tails past $`(1 + \max c)/2`$ and unqueried center gaps inside $`((1 - \min c)/2, (1 + \min c)/2)`$) merge first by Bernoulli KL margin so requested levels stay resolved across long and heavy-tailed streams. Each row reads the prediction plus the leaf's residual quantiles at $`\alpha / 2`$ and $`1 - \alpha / 2`$ ($`\alpha = 1 - \text{coverage}`$). A leaf's sketch starts empty at its split and reports null bounds until it has a residual, or whenever a requested quantile still falls inside a collapsed bucket. It describes the leaf's residual distribution without a coverage guarantee.
- **`"conformal"` (opt-in, locally scaled normalized conformal):** Each target keeps one sliding window of `leaf_conformal_window_rows` (default `1000`) normalized out-of-sample residuals $`R_i = \lvert y_i - \hat y_i \rvert / s(\text{leaf}_i)`$, where $`s(\text{leaf}_i) = \sqrt{S / (W - W_2 / W)}`$ is the leaf's cumulative reliability-weighted residual standard deviation. Each row emits $`[\hat y(x) - \hat q_{1-\alpha}\, s(\text{leaf}(x)),\; \hat y(x) + \hat q_{1-\alpha}\, s(\text{leaf}(x))]`$, where $`\hat q_{1-\alpha}`$ is the finite-sample conformal quantile of the window (Lei et al. 2018, section 5.2). Width is constant inside each leaf and adapts to noise shifts over roughly `leaf_conformal_window_rows` rows as $`\hat q_{1-\alpha}`$ updates across the tree. At equal weights, coverage is at least $`1 - \alpha`$ whenever window scores and the next row are exchangeable (approximately true while an online model learns). At unequal weights, the weighted quantile (Tibshirani et al. 2019) evaluates the next row at the window's mean weight, keeping bounds independent of the row's own weight (and invariant to uniform weight rescaling). Bounds stay null whenever $`s(\text{leaf})`$ is undefined or zero, or before the window satisfies $`\text{coverage} \cdot (n + 1) \le n`$. Each target tree reserves $`48 + 16 \cdot \texttt{leaf\_conformal\_window\_rows}`$ bytes inside `max_state_bytes` (zero bytes per leaf).

For an adaptive global-scale interval whose long-run coverage adjusts across distribution shifts and targets known late, use `conformal` ([DIAGNOSTICS.md](../DIAGNOSTICS.md#conformal-intervals)). Global `conformal` shares one error scale across the tree, so on heteroscedastic streams it over-covers quiet leaves and under-covers noisy leaves, whereas `leaf_interval_kind="conformal"` scales each bound by its own leaf's residual spread.

#### Example

**Capture piecewise nonlinearities and feature interactions that ridge regression misses.** Here `y` jumps across quadrants of `(x0, x1)` and interacts with `x2`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a piecewise nonlinear target with a quadrant-and-sign interaction.
rng = np.random.default_rng(7)
n = 4_000
x0, x1, x2 = rng.standard_normal((3, n))
y = 2.5 * (x0 > 0) - 2.0 * (x1 > 0.25) + 1.5 * ((x0 > 0) & (x2 < 0)) + 0.3 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y})

# Compare an incremental Hoeffding tree against non-decaying ridge regression.
tree = rp.spec.hoeffding_tree_regressor(
    "tree", targets=["y"], features=["x0", "x1", "x2"], grace_period=50.0, delta=1e-4,
)
ridge = rp.spec.ewridge(
    "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=float("inf"),
)
out = rp.ModelBank([tree, ridge]).fit_predict(df).tail(1_000)
for name in ("tree", "ridge"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:5} tail MAE: {mae:.3f}")
```

```text
tree  tail MAE: 0.270
ridge tail MAE: 1.059
```

**Fit two linear regimes, each with its own noise, and read an interval from each leaf.** Left of `x0 = 0` the target is one line with small noise; right of it, another with ten times the noise:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two lines meeting at x0 = 0, the right one ten times noisier.
rng = np.random.default_rng(21)
n = 6_000
x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
noise = np.where(x0 > 0, 0.5, 0.05) * rng.standard_normal(n)
y = np.where(x0 > 0, 2.0 - 3.0 * x1, -1.0 + 2.0 * x1) + noise
df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

# Fit each leaf kind and score the last 2,000 rows on each side.
for mode in ("mean", "adaptive"):
    tree = rp.spec.hoeffding_tree_regressor(
        "tree", targets=["y"], features=["x0", "x1"], leaf_prediction=mode, leaf_interval=0.9
    )
    out = rp.ModelBank([tree]).fit_predict(df).unnest("tree").tail(2_000)
    # Each side's error, 90% interval width and coverage.
    for right in (False, True):
        part = out.filter((pl.col("x0") > 0) == right)
        mae = part["resid_y"].abs().mean()
        held = part.select(pl.col("y").is_between(pl.col("leaf_lo_y"), pl.col("leaf_hi_y")).mean()).item()
        width = (part["leaf_hi_y"] - part["leaf_lo_y"]).mean()
        side = "right" if right else "left"
        print(f"{mode:8} {side:5} MAE {mae:.3f}, 90% interval width {width:.2f}, holds {held:.2f}")
```

```text
mean     left  MAE 0.134, 90% interval width 0.48, holds 0.89
mean     right MAE 0.506, 90% interval width 2.06, holds 0.90
adaptive left  MAE 0.042, 90% interval width 0.17, holds 0.90
adaptive right MAE 0.415, 90% interval width 1.70, holds 0.88
```

The adaptive leaves fit each line, so the left side's error falls to its noise; each leaf's interval is as wide as its own residuals, ten times wider on the noisy side.

#### Notes

**Drift adaptation by capped alternate subtrees.** A Hoeffding regression tree never forgets: after a concept shift its leaves hold the old target statistics and linear fits, and old splits remain. With `alternate_share` set in $(0, 1)$, every branch and leaf in each target tree watches the binary indicator $`e = \mathbb{1}\{\lvert y - \hat y_{\text{below}}\rvert > s_{\text{below}}\}`$. Both $`\hat y_{\text{below}}`$ and $`s_{\text{below}}`$ come from the actual leader leaf emitted below that node. When linear leaves are active, $`s_{\text{below}}`$ is the leaf model's out-of-sample residual standard deviation; otherwise it is the leaf's target standard deviation, or $0$ once a noiseless leaf has more than one effective row. Because $`e \in \{0, 1\}`$, Hoeffding's weighted two-mean drift test (`alternate_delta`, default `0.002`) needs no target-scale parameter and resists isolated gross outliers. A flagged rise grows an alternate subtree beside the node from one empty leaf, and the flag's fall drops it. Each alternate races the read from below on discordant rows ($`\lvert y - \hat y_{\text{alt}}\rvert \neq \lvert y - \hat y_{\text{below}}\rvert`$) by the exact McNemar sign test at `switch_significance` (default `0.05`) using Kish sizes. Along a row's path bottom-up, any leading alternate controls the emitted prediction and leaf interval before swapping in. A prune starts the node's watch over; a swap starts ancestor alternates' races over while keeping what they learned. Alternates per target stay within `alternate_share * (max_state_bytes / n_targets)` bytes and draw active observers from the target's cap. Each node's watch adds `73` bytes, each live alternate `36` beside its nodes, and each target's counters `24`. With `alternate_share` set, `ModelBank.summary()` reports total swaps in `n_replaced`, and `emit_n_replaced=True` adds per-target `n_replaced_<t>` (`Int64`) pre-row. A tree without `alternate_share` writes none of this and steps identically to the bit.

**Per-group memory cap and dynamic leaf deactivation.** `max_state_bytes` defaults to `256 KiB` (at most `max_total_bytes`), divided equally across targets. Each active leaf's observers occupy `features × (11 + 48 × max_slots)` bytes under the adaptive default `radius=None` (or `"auto"`), or `features × (2 + 48 × max_slots)` with an explicit float `radius`. Leaf linear models and interval sketches or conformal windows count inside the same cap. If a target's share fits fewer than four active leaves, spec construction emits a `ReadinessWarning` suggesting a larger `max_state_bytes` or smaller `max_slots`. Trees never refuse chunks at the cap: splitting pauses once tree structure alone would exceed the budget. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—leaves are ranked by squared target deviation `S` so only top-ranked leaves keep observers within remaining bytes. Deactivated leaves continue stepping their target means and reactivate with empty observers if their `S` rises back into range.

### `amf_regressor` — aggregated Mondrian forest regression

*API:* [`rheon.spec.amf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_regressor) — *Rust:* [`amf/regressor.rs`](../../crates/rheon-core/src/amf/regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#amf_regressor)

A forest of Mondrian trees for each target (Mourtada, Gaïffas and Scornet, 2021), grown online with no split test: a row outside a node's box of the features seen so far may cut it, at a random time and place. Each tree predicts an exact average over every pruning of itself, weighted by how well each node has predicted its rows, so the data choose how deep each prediction reads.

| property | specification |
|---|---|
| **Use when** | The target is a smooth or interacting nonlinear function of a few features and you want no grace period or split threshold to tune; use [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) for linear leaves or leaf intervals, [`krls`](#krls--online-kernel-regression) for a kernel fit. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>` (one forest per target; no `coef`). |
| **Cost & state** | $O(T \cdot \text{depth} \cdot k)$ a row for $T$ trees; $64 + m(48 + T(16 + N(64 + 16k)))$ bytes for $m$ targets and $N$ nodes a tree, $N$ set by `max_state_bytes` (default 64 MiB, at most the run's `max_total_bytes`; a bound the nodes its rows cut fill). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the trees and their weights accumulate every row alike. |
| **Warm-up & gates** | Default `min_weight=0`; no node's weight moves until the step's scale is above 0. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amf_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#amf_regressor). Its parameter names are river's `forest.AMFRegressor`'s.

#### The update

A node $v$ keeps the box $[l_v, u_v]$ of its rows' features, a split time $\tau_v$, the weighted mean $\mu_v$ of its rows' target and a log-weight. A row $(x, y)$ of weight $w$ walks each tree from the root. Where $x$ lies outside $v$'s box by $\eta(x) = \sum_j \max(0, x_j - u_{vj}) + \max(0, l_{vj} - x_j)$, an exponential time $E \sim \text{Exp}(\eta(x))$ is drawn. If $\tau_v + E$ comes before the child's split time (always, at a leaf), $v$ is cut on feature $j$ with probability $j$'s share of $\eta(x)$, at a threshold uniform in the gap, and a new leaf takes $x$. Each node on the path then updates, with $s^2$ the step's scale read before the row:

```math
\log w_v \leftarrow \log w_v - \texttt{step} \cdot w \cdot \frac{(\mu_v - y)^2}{2 s^2}, \qquad
\bar w_v = \tfrac12 w_v + \tfrac12 \bar w_{\text{left}} \bar w_{\text{right}}
```

the second (Context Tree Weighting, in logs) from the leaf back to the root, $\bar w$ of a leaf being its $w$. A tree predicts by mixing the means on $x$'s path, stopping at $v$ with probability $\tfrac12 w_v / \bar w_v$; the forest's prediction is its trees' mean. That mixture is the posterior average over every pruning of the tree, computed in one pass along the path.

**The step's scale.** Because squared loss is in squared target units, a fixed `step` weighs evidence differently at every target scale. In river's form (`step_scale="absolute"`, $s^2 = 1$) at `step=1`, a smooth target of standard deviation `0.33` gave an aggregated error `2.7` times the unaggregated one. The default `"residual"` divides by the forest's own mean squared out-of-sample error over prior rows, $s^2 = \sum w_r (y_r - \hat y_r)^2 / \sum w_r$, where each $\hat y_r$ is the pre-row prediction. Weights then act as a Gaussian likelihood at the forest's measured noise, so shifting or rescaling `y` shifts or rescales every prediction. `"target"` divides by the target's own weighted variance instead. On a grid of three synthetic functions and five noise levels at two caps and two lengths (`60` cells), `"residual"` erred less than `"target"` in `47` cells (by up to `23%`) and at most `3.2%` more in the others. Tracking the scale uses `16` bytes per target and reuses each row's pre-row prediction. The scale of `weight` does reach the predictions, since each log-weight adds `weight` times the scaled loss, and heavier rows trust deep nodes sooner. Divide `weight` by a typical value, so that it is about `1`.

#### Example

**Fit a smooth surface with no split test to tune.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# A smooth surface over two features, with noise of sd 0.1.
rng = np.random.default_rng(3)
n = 4_000
x0, x1 = rng.uniform(0.0, 1.0, (2, n))
y = np.sin(4.0 * x0) + np.cos(3.0 * x1) + 0.1 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

# The forest and a single tree side by side, scored on the last 1,000 rows.
forest = rp.spec.amf_regressor("forest", targets=["y"], features=["x0", "x1"])
tree = rp.spec.hoeffding_tree_regressor("tree", targets=["y"], features=["x0", "x1"])
out = rp.ModelBank([forest, tree]).fit_predict(df).tail(1_000)
for name in ("forest", "tree"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:6} tail MAE: {mae:.3f}")
```

```text
forest tail MAE: 0.087
tree   tail MAE: 0.159
```

#### Notes

**Default 64 MiB cap and node budget.** Each distinct row outside a leaf's box adds two nodes, so a tree reaches its node budget `N` after roughly `N / 2` rows of deepening. `max_state_bytes` defaults to `64 MiB` per group (compared with `256 KiB` on other models) because a forest's accuracy on a long stream depends on how deep its trees can grow. Any cap up to `max_total_bytes` (`1 GiB` by default) is accepted, and increasing both gives each group more capacity ([Lift a cap](../how-to/bound-memory.md#lift-a-cap)). At `64 MiB` with `10` trees and `1` target, each tree holds `69,904` nodes at `2` features (~`35,000` rows of deepening), `29,959` at `10` features, and `7,767` at `50`. With `10` features, `4` targets hold `7,489` nodes per tree, and `100` trees hold `2,995`. The budget splits equally across targets and trees and is a ceiling rather than an upfront allocation: a bank of `G` groups that each reach the cap holds `G` times it.

**Post-saturation behavior and resuming.** When a tree first reaches its node budget, the bank emits a one-time readiness warning (`ReadinessWarning`). The forest stops cutting and keeps learning in its existing nodes, stretching their leaf boxes without growing deeper. Increasing `max_state_bytes` on a saturated forest allows new splits only in newly reached regions outside already-stretched leaf boxes, so start under a larger `max_state_bytes` (or fewer `n_estimators`) when trees must deepen across a long stream. Loading a saved forest under a smaller `max_state_bytes` than its held bytes is refused. Pass `max_state_bytes` at least as large as the saved forest to resume.

**Accuracy, memory, and feature scale.** A node here takes `96` to `224` bytes versus `870` to `1,190` bytes in river's unbounded Python trees. On a smooth target of `10` features after `20,000` rows, tail RMSE stood `60%` above river's at `256 KiB`, `8%` above at `16 MiB`, and `3%` below at `64 MiB`. At `2` features, every cap from `4 MiB` up stayed within `3.5%`. See [Choose a forest's memory cap](../how-to/choose-a-forests-memory-cap.md) to size the cap and `n_estimators`. Because cut rates depend on each feature's raw extent, give features of comparable spread.

### `hat_regressor` — Hoeffding adaptive tree regression

*API:* [`rheon.spec.hat_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_regressor) — *Rust:* [`hat/regressor.rs`](../../crates/rheon-core/src/hat/regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#hat_regressor)

A Hoeffding regression tree for each target (Bifet and Gavaldà, 2009) whose every branch watches its own absolute error with an ADWIN detector. When a branch's error rises, it grows an alternate subtree beside itself from the rows that reach it; once both have seen enough rows, a test swaps the alternate in when it errs less, or prunes it when it errs more. The tree replaces what a drift made stale, branch by branch, with no decay.

| property | specification |
|---|---|
| **Use when** | The target is a nonlinear function of the features whose relationship changes abruptly; use [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) for a stationary stream or leaf intervals, [`amf_regressor`](#amf_regressor--aggregated-mondrian-forest-regression) for a forest. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, optional `n_replaced_<t>` (`emit_n_replaced=True`; one tree per target; no `coef`). |
| **Cost & state** | A row walks the main and alternate paths, stepping each node's detector, and updates an active leaf's `k` observers; the state is what [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree)'s nodes hold plus `1,976` bytes a node reserved for its detector (a window of at most `2048` errors), within `max_state_bytes / T` for each of $T$ targets (default 256 KiB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the tree accumulates every row alike, and forgets a past concept through its detectors. |
| **Warm-up & gates** | Default `min_weight=0`; a target is predicted from its first non-null row. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hat_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#hat_regressor). Its parameter names are river's `tree.HoeffdingAdaptiveTreeRegressor`'s.

#### The update

The tree splits as [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree)'s does, with the same leaf models. A row $(x, y)$ of weight $w$ is weighted at the leaves by a draw $k \sim \text{Poisson}(1)$ (online bagging's, $k = 1$ without `bootstrap_sampling`), and every node $v$ on its main and alternate paths adds its pre-row absolute error $e_v = |y - \hat y_v|$ to its detector. A detected rise grows an alternate leaf at $v$. Once both $v$ and its alternate have seen more than `drift_window_threshold` rows, a two-sided Welch test of their mean errors decides:

```math
z = \frac{|\bar e_{\text{alt}} - \bar e_v|}{\sqrt{s^2_{\text{alt}} / n_{\text{alt}} + s^2_v / n_v}}, \qquad
2\Phi(-z) \le \texttt{switch\_significance} \Rightarrow \begin{cases}\text{swap the alternate in} & \bar e_{\text{alt}} < \bar e_v \\ \text{prune it} & \text{otherwise}\end{cases}
```

with a zero standard error significant when the means differ. A prediction averages every leaf the row reaches, main and alternate. A split inside an alternate grows the alternate, never the main branch beside it, and the subtrees a swap or prune leaves unreachable are freed at the end of the row.

#### Example

**Follow a relationship that changes sign halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# A target whose relationship to x0 changes sign halfway.
rng = np.random.default_rng(22)
n = 8_000
x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
y = sign * np.where(x0 > 0.0, 1.5 * x1, 2.0 - x1) + 0.1 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

# The adaptive tree and the Hoeffding tree it extends, on the same rows.
kw = dict(targets=["y"], features=["x0", "x1"], grace_period=50.0)
adaptive = rp.spec.hat_regressor("adaptive", **kw)
plain = rp.spec.hoeffding_tree_regressor("plain", **kw)
out = rp.ModelBank([adaptive, plain]).fit_predict(df).tail(2_000)
for name in ("adaptive", "plain"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:8} tail MAE after the flip: {mae:.3f}")
```

```text
adaptive tail MAE after the flip: 0.118
plain    tail MAE after the flip: 0.390
```

#### Notes

**At the cap.** The leaves of least promise give up their observers and stop splitting, and no alternate is grown; the tree goes on learning its leaf sums, leaf models and detectors. Loading a saved tree under a smaller `max_state_bytes` sheds observers, then alternates, to fit; a tree whose structure alone is larger is refused.

**Against river.** Over 12 seeds of 6,000 rows whose piecewise-linear target flips sign halfway, tail MAE `0.119` against river 0.26.1's `0.177`: river's alternate leaf, at its first split, overwrites the main branch it stands beside, so it never swaps.

### `sgt_regressor` — stochastic gradient tree regression

*API:* [`rheon.spec.sgt_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_regressor) — *Rust:* [`sgt/regressor.rs`](../../crates/rheon-core/src/sgt/regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#sgt_regressor)

A stochastic gradient tree for each target (Gouk, Pfahringer and Frank, 2019) whose leaves hold a value, not a model. Each leaf keeps the mean and variance of the squared error's gradient and Hessian at its value, overall and by quantization bin of each feature (the dynamic quantizer of Mastelini and de Carvalho, 2021). At each test it asks whether a Newton step of the leaf's value lowers the loss, and whether splitting at the best cut lowers it further, and acts only when an F-test says so at level `delta`.

| property | specification |
|---|---|
| **Use when** | The target is a nonlinear function of the features and you want the loss itself, not a proxy such as variance reduction, to decide each split; use [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) for linear leaves or leaf intervals, [`hat_regressor`](#hat_regressor--hoeffding-adaptive-tree-regression) when the relationship drifts. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>` (one tree per target; no `coef`). |
| **Cost & state** | A row walks one path a target and updates its leaf's statistics and one bin a feature. Each leaf holds `155 + 8 k` bytes on $k$ features and each branch `20`; an active leaf adds `34 + 56 * max_bins` bytes a feature (`1,826` at the default 32 bins), within `max_state_bytes / T` for each of $T$ targets (default 256 KiB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the tree accumulates its gradients over every row alike. |
| **Warm-up & gates** | Default `min_weight=0`; a target is predicted from its first non-null row: at the weighted mean of its rows until the first split, or from `init_pred` where it is given. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgt_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#sgt_regressor). Its parameter names are river's `tree.SGTRegressor`'s, with `radius` and `std_prop` its `DynamicQuantizer`'s.

#### The update

A row $(x, y)$ of weight $w$ reaches leaf $L$, whose prediction $\hat y$ is the sum of the step values on its path from the root's starting prediction. With $g = \hat y - y$ and $h = 1$, $L$ adds $(g, h)$ at weight $w$ to its running means and variances, overall and in the bin of $x_f$ for each feature $f$. Rows are counted by Kish's $n = W^2 / \sum w^2$. Once $L$ has taken `grace_period` of them since its last test, it finds the Newton step $v_0$ of its own value. For each cut of each feature (the bins left of it merged against the rest) it finds the steps $v_j$ of the two sides, and the mean change of a row's loss from $v_0$ to them:

```math
v = -\frac{\bar g}{\bar h + \lambda}, \qquad
\Delta L = \sum_j \frac{W_j}{W} \left[ (v_j - v_0)\,\bar g_j + \tfrac{1}{2} (v_j^2 - v_0^2)\,\bar h_j \right]
```

with $\lambda$ = `lambda_value`. The cut of least $\Delta L$ splits $L$ when $\Delta L + 2 \gamma s^2 / n < 0$ ($\gamma$ = `gamma`, $s^2$ the leaf's variance of $g$) and both its tests pass at `delta` over the number of cuts scored. Otherwise the leaf moves its value by $v_0$, when that step's test passes at `delta` on the rows since its last step. The tests are of the slope of a row's loss at the start of the change, $d = (v_j - v_0)(g + v_0 h)$ for a cut and $d = v_0 g$ for the step:

```math
F = \frac{\bar d^{\,2}}{\mathop{\mathrm{Var}}\nolimits(\bar d)}, \qquad
\mathop{\mathrm{Var}}\nolimits(\bar d) = \frac{\sum_i w_i^2 (d_i - \bar d)^2}{W^2 (1 - 1/n)}
```

A test passes when $\bar d < 0$ and $P(F_{1, n-1} > F)$ is under its level. At unit weights the step's is the $t$ test that the leaf's mean error is 0. The variance takes each row's own squared deviation, so it is right whether heavier rows are noisier, quieter or neither.

It needs rows that show their noise. A side of a cut with few rows that happen to be alike shows none, and looks certain. So a cut must also pass the test that its two sides have one law, with $r = g + v_0 h$:

```math
F = \frac{\bar d^{\,2}}{\frac{s^2}{W^2} \sum_j (v_j - v_0)^2 \sum_{i \in j} w_i^2}, \qquad
s^2 = \frac{\sum_j \sum_{i \in j} w_i^2 (r_i - \bar r_j)^2}{\sum_i w_i^2 \, (1 - 2/n)}
```

on $F_{1, n-2}$, at unit weights the two-sample $t$ test of the sides' errors. Alone it would fail where the few rows are the noisier, which the first test sees. The step has no second side, so it has only the first test: a leaf whose rows are so far all alike moves to near their mean, and later rows move it back.

A step of the leaf's value moves both sides of a cut alike and leaves the evidence for the cut as it was. So the bins outlast it, every gradient in them moved by $v_0$, and only the leaf's own statistics start again. First, the rows since the last test are compared with the leaf's earlier ones, by Welch's test and by the two-sample test of equal variances. If their mean errors differ at `delta` in both, the target has moved, and the bins start again too.

#### Example

**Reach the noise floor on a piecewise-constant target.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Four regions of constant level over three features, uniform noise.
rng = np.random.default_rng(31)
n = 4_000
x0, x1, x2 = rng.uniform(-1.0, 1.0, (3, n))
level = np.where(x0 > 0.0, np.where(x1 > 0.0, 3.0, 1.0), np.where(x2 > 0.0, -1.0, -3.0))
y = level + 0.2 * (rng.uniform(size=n) - 0.5)
df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y})

# The gradient tree and the Hoeffding tree, on the same rows.
kw = dict(targets=["y"], features=["x0", "x1", "x2"], grace_period=50.0)
sgt = rp.spec.sgt_regressor("sgt", delta=0.01, **kw)
plain = rp.spec.hoeffding_tree_regressor("plain", leaf_prediction="mean", **kw)
out = rp.ModelBank([sgt, plain]).fit_predict(df).tail(2_000)
for name in ("sgt", "plain"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:5} tail MAE: {mae:.3f} (the noise's own: 0.050)")
```

```text
sgt   tail MAE: 0.049 (the noise's own: 0.050)
plain tail MAE: 0.081 (the noise's own: 0.050)
```

#### Notes

**At the cap.** The leaves of least promise give up their bins and stop splitting, and go on moving their values. Loading a saved tree under a smaller `max_state_bytes` sheds bins to fit; a tree whose structure alone is larger is refused.

**Units.** Multiplying every weight by a constant changes no output, since $n$, the means and the variances do not move. Multiplying a target by a constant, or adding one to it, does the same to its predictions and changes no split: `gamma` is counted in the leaf's variance, `lambda_value` against a Hessian of 1, and the root starts from its rows' mean. A given `init_pred` is in the target's unit.

**What `delta` asks.** It is the level of one test, and a leaf tests every `grace_period`. On the smaller side of a cut $F$ is at most about the number of rows there, however clean the cut. At the defaults a split therefore needs about 40 rows on its smaller side.

**Against the paper.** Two rules differ. Gouk et al. test the split against leaving the leaf as it is, so once the leaf's value is significantly off, a cut that adds nothing passes. On `y = 0.2` plus unit noise and four features their rule split 91 of 100 runs of 20,000 rows; here a cut must beat the leaf's own step, and none was split. They also test the change of loss, not its slope. At a fitted step the change has half the slope's mean, so their test asks for twice the $t$ that `delta` names.

**Against river.** Over 50 seeds of the four regions above, the tail MAE averages 6% below that of river 0.26.1's `SGTRegressor`, and is never more than 1% above it. River tests splits as the paper does, and after a leaf moves its value it keeps the weight of its last test, so its tests come further apart each time.

### `amrules` — adaptive model rules

*API:* [`rheon.spec.amrules`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amrules) — *Rust:* [`amrules.rs`](../../crates/rheon-core/src/amrules.rs) — *Outputs:* [fields](../OUTPUTS.md#amrules)

A set of rules for each target (Almeida, Ferreira and Gama, 2013; Duarte, Gama and Bifet, 2016), each a conjunction of thresholds `x_f <= t` or `x_f > t`. Each rule has a model of its own: the mean of its rows, a linear model, or whichever of the two has the lower faded error. A default rule takes the rows no rule covers. Each rule grows a literal by the Hoeffding tree's test of variance reduction; when the default rule grows one, the literal starts a new rule. Each rule's ADWIN detector watches its absolute error and drops the rule when it rises, and a row far outside a rule's feature moments does not teach it.

| property | specification |
|---|---|
| **Use when** | The target is a nonlinear function of the features and you want the fit read as rules; use [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree) for a tree, [`hat_regressor`](#hat_regressor--hoeffding-adaptive-tree-regression) for a tree that regrows its branches on drift. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, optional `n_dropped_<t>` (`emit_n_dropped=True`; one rule set per target; no `coef`). |
| **Cost & state** | A row tests the rules' literals, then scores and teaches the rule that covers it (every covering rule under `ordered_rule_set=False`): its $k$ feature moments, its model, its detector, and while it may grow, one bin a feature. Each rule holds `64` bytes, `16` a literal, `32` a feature, its model and `1,976` for its detector; a rule that may grow adds up to `11 + 48 * max_slots` bytes a feature, within `max_state_bytes / T` for each of $T$ targets (default 256 KiB). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the rules accumulate every row alike and forget a past concept by their detectors. |
| **Warm-up & gates** | Default `min_weight=0`; a target is predicted from its first non-null row. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.amrules), and output fields in [OUTPUTS.md](../OUTPUTS.md#amrules). Its parameter names are river's `rules.AMRules`'s; `fading_factor` defaults to `0.95` rather than river's `0.99`, which left the higher tail MAE over 20 seeds of two linear pieces (`0.439` against `0.395`).

#### The update

A row $x$ of weight $w$ and target $y$ is learned by the first rule that covers it (each covering rule under `ordered_rule_set=False`), or by the default rule when none does. Once a rule has taken more than `m_min` of Kish weight, it skips the row when its anomaly score falls below `anomaly_threshold`:

```math
s(x) = \frac{1}{|J|} \sum_{j \in J} \ln \frac{2 v_j}{v_j + (x_j - \mu_j)^2}, \qquad
J = \{\, j : (x_j - \mu_j)^2 > v_j \,\}
```

with $\mu_j$ and $v_j$ the rule's weighted mean and variance of feature $j$, and $s = 0$ when $J$ is empty: Cantelli's bound on the probability of so large a deviation, in logs. Otherwise its detector takes $|y - \hat y|$, and a rise drops the rule (the default rule starts again). The rule then updates its moments, its model and its bins at weight $w$. Every `n_min` of Kish weight $n$ it compares the cuts of each feature by variance ratio:

```math
\mathrm{VR} = 1 - \frac{W_L}{W} \frac{v_L}{v} - \frac{W_R}{W} \frac{v_R}{v}, \qquad
\varepsilon = \sqrt{\frac{\ln(1/\delta)}{2n}}
```

and adds the best cut's side of lower variance as a literal when $\mathrm{VR}_1 > 0$ and $\mathrm{VR}_1 - \mathrm{VR}_2 > \varepsilon$ or $\varepsilon <$ `tau` ($\delta$ = `delta`). A prediction is the first covering rule's, the mean of every covering rule's under `ordered_rule_set=False`, or the default rule's.

#### Example

**Learn two linear pieces as rules.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two linear pieces split at x0 = 0, uniform noise.
rng = np.random.default_rng(33)
n = 4_000
x0, x1, x2 = rng.uniform(-1.0, 1.0, (3, n))
y = np.where(x0 > 0.0, 2.0 * x1 - x2 + 1.5, -1.5 * x1 + 0.5 * x2 - 1.5)
y = y + 0.1 * (rng.uniform(size=n) - 0.5)
df = pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y})

# The rules, and one linear fit of every row, on the same rows.
kw = dict(targets=["y"], features=["x0", "x1", "x2"])
rules = rp.spec.amrules("rules", n_min=50.0, delta=0.01, pred_model="ridge", **kw)
line = rp.spec.ewridge("line", half_life=float("inf"), **kw)
out = rp.ModelBank([rules, line]).fit_predict(df).tail(2_000)
for name in ("rules", "line"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:5} tail MAE: {mae:.3f} (the noise's own: 0.025)")
```

```text
rules tail MAE: 0.331 (the noise's own: 0.025)
line  tail MAE: 1.043 (the noise's own: 0.025)
```

#### Notes

**At the cap.** The rules with the most literals, and among them the least spread in their target, give up their bins and stop growing, and no rule is added; the rules go on learning their models, moments and detectors. Loading a saved bank under a smaller `max_state_bytes` sheds bins, then the newest rules, to fit.

**Against river.** Over 50 seeds of two linear pieces in four features, the tail MAE at the defaults (`n_min=50`, `delta=0.01`) is `0.403` against river 0.26.1's `0.692`, and lower on 49 seeds. The anomaly score there has a pole where a feature's deviation nears one standard deviation, which can mask a spike in another feature, and the linear model truncates a fractional weight to a whole count; neither is copied. A rule there is also dropped when its error falls, which deletes a linear rule on many features while it converges: on a stationary stream in 16 features, the tail MAE was `0.61` with the detectors and `0.09` without. Here a fall empties the detector and keeps the rule. On the example's stream above, a Hoeffding tree with ridge leaves reaches a tail MAE of `0.128` against the rules' `0.331`.

### `arf_regressor` — adaptive random forest regression

*API:* [`rheon.spec.arf_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_regressor) — *Rust:* [`arf/regressor.rs`](../../crates/rheon-core/src/arf/regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#arf_regressor)

An adaptive random forest for regression (Gomes et al., 2018): for each target, `n_models` Hoeffding regression trees. Each tree learns from its own Poisson resample of the rows and splits each new leaf on a random subset of the features. Each tree watches its absolute error with two ADWIN detectors. A warning starts a background tree beside it, and a confirmed rise replaces the tree with its background tree. The forest predicts the median of its trees, or their mean.

| property | specification |
|---|---|
| **Use when** | The target is a nonlinear function of the features whose form changes abruptly, and you want a forest rather than one tree; use [`hat_regressor`](#hat_regressor--hoeffding-adaptive-tree-regression) for one tree that regrows its branches, or [`amf_regressor`](#amf_regressor--aggregated-mondrian-forest-regression) for a smooth fit on a stationary stream. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, optional `n_replaced_<t>` (`emit_n_replaced=True`; one forest per target; no `coef`). |
| **Cost & state** | A row walks one path in each tree and its background tree, steps two detectors a tree, and updates an active leaf's observers for its `m` drawn features and its leaf model over all $k$. Each tree reserves `1,976` bytes for each detector, each branch `20` and each leaf `51 + 4m` and its model, an active leaf's observers what [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree)'s do, each tree within `max_state_bytes / (T * n_models)` for $T$ targets (default 256 KiB in all). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`: the trees accumulate every row alike, and forget a past concept by replacing a tree its drift detector flags. |
| **Warm-up & gates** | Default `min_weight=0`; a target is predicted from its first non-null row. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.arf_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#arf_regressor). Its parameter names are river's `forest.ARFRegressor`'s.

#### The update

Each tree $i$ grows as [`hoeffding_tree_regressor`](#hoeffding_tree_regressor--incremental-regression-tree)'s does, splitting on the `max_features` features each new leaf draws; its leaf model reads all $k$. A row of target $y$ and weight $w$ gives each tree the error $e_i = |y - \hat y_i|$ of its pre-row prediction, and its warning and drift detectors take $e_i$. A rise in the mean of $e_i$ at `warning_delta` starts a background tree; a rise at `adwin_delta` replaces tree $i$ with it. Then tree $i$ and its background tree learn the row at weight $k_i w$, $k_i \sim \text{Poisson}(\lambda)$ with $\lambda$ = `lambda_value`. The prediction is the median (`aggregation="median"`) or mean of the $\hat y_i$; under `weighted_vote`, weighted by

```math
v_i = \sum_j \mathrm{MSE}_j - \mathrm{MSE}_i
```

normalized to sum to $1$, with $\mathrm{MSE}_i$ tree $i$'s weighted squared error since it last started. A detector cut to a lower error is a tree converging, so it replaces nothing. On a stationary linear stream in 16 features, river's rule of acting on a cut either way replaced trees 268 times in 100,000 rows; acting on a rise alone replaced none.

#### Example

**Follow a relationship whose sign flips halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two linear pieces split at x0 = 0, their sign flipped halfway.
rng = np.random.default_rng(5)
n = 8_000
x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
y = sign * np.where(x0 > 0.0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

# The forest, and the same forest with its detectors off.
kw = dict(targets=["y"], features=["x0", "x1"])
forest = rp.spec.arf_regressor("forest", **kw)
blind = rp.spec.arf_regressor("blind", adwin_delta=0.0, warning_delta=0.0, **kw)
out = rp.ModelBank([forest, blind]).fit_predict(df).tail(2_000)
for name in ("forest", "blind"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:6} MAE after the flip: {mae:.3f}")
```

```text
forest MAE after the flip: 0.117
blind  MAE after the flip: 0.191
```

#### Notes

**At the cap.** The leaves of least promise give up their observers and stop splitting, and no background tree is started; the trees go on learning their leaf sums, leaf models and detectors. Loading a saved forest under a smaller `max_state_bytes` sheds observers to fit; a forest whose structure alone is larger is refused.

**Against river.** Over 10 seeds of 2,000 rows of two linear pieces whose sign flips halfway, tail MAE `0.19` against river 0.26.1's `0.61`, lower on all 10.

### `online_bagging_regressor` — online bagging of a regression model

*API:* [`rheon.spec.online_bagging_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_regressor) — *Rust:* [`ensemble/bagging.rs`](../../crates/rheon-core/src/ensemble/bagging.rs) — *Outputs:* [fields](../OUTPUTS.md#online_bagging_regressor)

Online bagging (Oza and Russell, 2001) of a base regression model: `n_models` copies of the base, each learning every row a Poisson number of times, so that the copies differ as bootstrap resamples do; the prediction is their mean or median. Under `method="adwin"` each copy watches its absolute error with an ADWIN detector, and when one finds a rise, the copy with the highest error is replaced by a fresh copy of the base; `method="leveraging"` adds a heavier resample. `rheon.spec.online_bagging(spec)` builds the same spec from a base's finished spec.

| property | specification |
|---|---|
| **Use when** | A regression model you already use should be steadier, or should follow a relation that moves; use [`arf_regressor`](#arf_regressor--adaptive-random-forest-regression) for a forest whose trees also split on random feature subsets. |
| **Inputs & outputs** | `targets`, `features`, `base` → `pred_<t>`, `resid_<t>`, optional `n_replaced` (`emit_n_replaced=True`; no `coef`). |
| **The base** | A model table: `ewridge`, `rls`, `lasso` (one penalty), `ftrl`, `sgd`, `glm` (no `offset` or `exposure`), `pa`, `huber`, `quantile`, `expectile`, `isotonic`, `krls`, `amrules`, `hoeffding_tree_regressor`, `hat_regressor` or `sgt_regressor`. A base that draws random numbers of its own (`hat_regressor`'s `bootstrap_sampling`) draws from a separate stream in each copy, and a replacement takes a stream no copy has used; its `seed` is the wrapper's unless its table sets one. |
| **Cost & state** | A row reads and steps each copy `k` times for its draw `k` and steps a detector a copy. The wrapper holds `64` bytes, the base once, per copy `8` bytes and its detector's `1,040`, and a weight a target; the rest of `max_state_bytes` (default 256 KiB) is split equally among the copies. The default `min_weight` keeps `12` bytes a target more, outside that cap. |
| **Decay & window** | The spec's `half_life` or `lam` is the base's, and the wrapper's own sums take the same factor; `weight_sum` is the base's own to the bit, whatever the copies draw. Refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` is the base's, a count of rows: the wrapper holds it against Kish's $(\sum w)^2/\sum w^2$ of each target's own rows, and one you give against their weight. The copies hold none. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.online_bagging_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#online_bagging_regressor). Its parameter names are river's `ensemble.BaggingRegressor`'s.

#### The update

A row of targets $y$ and weight $w$, after its read, gives copy $i$ the error $e_i$, the mean over the targets of $|y_t - \hat y_{i,t}|$ from its pre-row prediction, and its detector takes $e_i$. A rise in the mean of $e_i$ at `adwin_delta` replaces the copy with the highest error by a fresh copy of the base. Then copy $i$ learns the row at weight $w$, $k_i$ times, $k_i \sim \text{Poisson}(\lambda)$ with $\lambda$ = `lambda_value`. The prediction is the mean (`aggregation="mean"`, the default) or median of the copies' predictions, over the copies that read. Over a `quantile` or `expectile` base it is the mean of the copies' own levels, not a level of their pooled distribution.

#### Example

**Bag a tree under ADWIN, and follow a relationship whose sign flips halfway.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two linear pieces split at x0 = 0, their sign flipped halfway.
rng = np.random.default_rng(5)
n = 6_000
x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
y = sign * np.where(x0 > 0.0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

# One tree, and ten copies of it under ADWIN.
kw = dict(targets=["y"], features=["x0", "x1"])
tree = rp.spec.hoeffding_tree_regressor("tree", **kw)
bag = rp.spec.online_bagging(rp.spec.hoeffding_tree_regressor("bag", **kw), method="adwin")
out = rp.ModelBank([tree, bag]).fit_predict(df).tail(1_000)
for name in ("tree", "bag"):
    mae = out[name].struct.field("resid_y").abs().mean()
    print(f"{name:4} MAE after the flip: {mae:.3f}")
```

```text
tree MAE after the flip: 0.282
bag  MAE after the flip: 0.151
```

#### Notes

**At the cap.** The copies give up what they can to fit their share, and a copy whose structure alone is larger than its share is refused at the start. Loading a saved ensemble under a smaller `max_state_bytes` sheds what each copy can.

**A base that refits its first rows.** `glm`, `huber`, `quantile`, `expectile` and `sgd` under the Huber loss hold their first rows until a refit runs. Alone, each takes a whole `max_state_bytes` for them; here each copy holds them inside its own share, so ten copies refit on about a tenth of the rows. A larger `max_state_bytes` gives longer refits. Once every refit has run the rows are given back, but under a detector the room stays reserved, since any copy may be replaced by one that refits again.

**A `krls` base keeps fewer atoms.** Alone, `krls` keeps up to 100, whose matrices take about 80 KB. Each copy keeps the most that its share holds full, 49 for ten copies of two features under the default 256 KiB, unless the base's table sets `max_atoms`. That costs accuracy where the stream needs more. On `y = sin(2 x0) cos(x1)` plus noise of standard deviation 0.3, 4,000 rows at `gamma=1.0`, the bag's root mean squared distance from the noiseless surface over the second half was 0.101 with 49 atoms a copy and 0.055 with 100, over 12 streams. A `max_state_bytes` of 1 MiB holds 100. On a smoother surface, or where the kernel's measured width needs few atoms, the two are the same fit.

**An `isotonic` base** keeps one point a distinct `x`, so the rows size it. A copy past its share would learn nothing more, so the bank refuses the run there. It does the same for `isotonic` alone at its cap. Round the feature, or set a larger `max_state_bytes`.

### `dynamic_factor` — a dynamic factor model

*API:* [`rheon.spec.dynamic_factor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dynamic_factor) — *Rust:* [`dynamic_factor.rs`](../../crates/rheon-core/src/dynamic_factor.rs) — *Outputs:* [fields](../OUTPUTS.md#dynamic_factor)

A panel of `n` series driven by `r` unobserved common factors that follow a VAR(`p`), with an independent error on each series: statsmodels' `DynamicFactor` with a diagonal error covariance. A Kalman filter tracks the factors, a fixed-lag smoother revises them a set number of rows later, and the loadings, variances and VAR are estimated online by expectation-maximization.

| property | specification |
|---|---|
| **Use when** | Many series move together because of a few drivers, and you want each series predicted from them or the drivers themselves; use [`vector_ar`](#vector_ar--a-vector-autoregression-with-granger-tests) when each series' own lags predict the others, or [`pca`](covariance-and-moments.md#pca--streaming-principal-components) for the directions of most variance with no dynamics. |
| **Inputs & outputs** | `targets` (two or more), `n_factors`, optional `factor_order`, `smooth_lag`, `params` → `pred_<t>`, `resid_<t>`, `factor<j>`, optional `smoothed_factor<j>` and `smoothed_for`, `coef`. |
| **Cost & state** | A row costs $O(nr^3 + m^3)$ with $m = r(p+1)$: the filter collapses the row's series to `r` numbers, and each series is regressed on the `r` factors. State is $O(nr^2 + m^2)$, about 20 KB at `n = 100`, `r = 3`, `p = 2`, plus, until the start, its test's `8 (3n + 1)` bytes and its buffer's `8 (n + 3)` a row within `max_state_bytes`. |
| **Decay & window** | `half_life` or `lam` decay the estimate's statistics; without one every learned row counts alike, so give one where the loadings may change. A long gap keeps enough of the old rows to hold the fit. Refused beside `params`, and `window_size` is refused. |
| **Warm-up & gates** | Default `min_weight=0`; buffers the first rows until a batch fit converges, leaves every series' variance more than four residual degrees of freedom, and predicts the rows after it better than each series' own mean and variance do (an e-process at `0.001`), emitting `below_warm_rows`, `not_identified`, `series_fitted_exactly`, `not_converged` or `on_bound` (a VAR that is not stable) meanwhile. |

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dynamic_factor), and output fields in [OUTPUTS.md](../OUTPUTS.md#dynamic_factor). `features` is refused, and so is delayed learning (`embargo`, `label_clock`): the factors step once a learned row.

**The two-step form composes already.** Two specs in one plan do the same job: [`pca`](covariance-and-moments.md#pca--streaming-principal-components)'s `pc<j>_score` fields fed to `vector_ar` as targets. That form re-estimates the components on every row, so the VAR learns from a basis that moves under it, and it reads the factors from the current row alone. Here the two are one likelihood. The factors are filtered through their VAR, a series' null leaves that series out of the row, and the loadings are fitted with the dynamics.

#### The update

The model, with the state `α_t = [f_t, …, f_{t-p}]` started from its stationary distribution:

```math
\begin{aligned}
y_t &= \mu + \Lambda f_t + \varepsilon_t, & \varepsilon_t &\sim N(0, \mathop{\mathrm{diag}}\nolimits \sigma^2) \\
f_t &= A_1 f_{t-1} + \dots + A_p f_{t-p} + \eta_t, & \eta_t &\sim N(0, I)
\end{aligned}
```

Each row predicts `a⁻ = T a`, `P⁻ = T P Tᵀ + Q` and `pred_i = μ_i + λ_iᵀ a⁻_f` before its targets are read. Its update collapses the observed series `O` to `r` numbers (Jungbacker and Koopman, 2015), so a row's cost grows with `n r²`, never `n²`:

```math
\begin{aligned}
C &= \sum_{i \in O} \lambda_i \lambda_i^\top / \sigma_i^2, & u &= \sum_{i \in O} \lambda_i (y_i - \text{pred}_i) / \sigma_i^2 \\
S &= (P^-_{ff})^{-1} + C, & G &= P^-_{\cdot f} (P^-_{ff})^{-1} \\
a &= a^- + G S^{-1} u, & P &= P^- - G (P^-_{ff} - S^{-1}) G^\top
\end{aligned}
```

**The estimate.** Online EM keeps decayed sufficient statistics of the filtered moments, `E[α αᵀ] = a aᵀ + P`, and solves the M-step again on every learned row. The factors have one Gram `S` of `[1, α_t]`, whose corner is the weight `V`. Each series has its own sums over the rows that observed it, taken about its own weighted means. For a row of weight `w`, after every sum has decayed:

```math
\begin{aligned}
V_i &\mathrel{+}= w, \qquad g = (V_i - w) / V_i, \qquad u = y_i - \bar y_i, \qquad v = a_f - \bar f_i \\
C_i &\mathrel{+}= w\,g\,u\,v, \qquad M_i \mathrel{+}= w\,g\,u^2, \qquad G_i \mathrel{+}= w\,(g\,v v^\top + P_{ff}) \\
\bar y_i &\mathrel{+}= (w / V_i)\,u, \qquad \bar f_i \mathrel{+}= (w / V_i)\,v \\
R_i &\mathrel{+}= w\,e_i^2, \qquad H_i \mathrel{+}= w\,h_i, \qquad e_i = y_i - \mu_i - \lambda_i^\top a_f, \qquad h_i = \lambda_i^\top P_{ff} \lambda_i / \sigma_i^2
\end{aligned}
```

The M-step moves the factors' origin to their weighted mean `δ`, fits the VAR, and regresses each series on a constant and the factors:

```math
\begin{aligned}
\delta &= S_f / V, & S,\ \bar f_i,\ a &\leftarrow \text{the same with every factor less } \delta \\
A &= S_{fx} S_{xx}^{-1}, & Q &= (S_{ff} - A S_{fx}^\top) / V \\
\lambda_i &= G_i^{-1} C_i, & \mu_i &= \bar y_i - \lambda_i^\top \bar f_i, \qquad \sigma_i^2 = R_i / (V_i - H_i)
\end{aligned}
```

The factor noise `Q` is estimated free, then the factors are rotated back to `Q = I` (parameter-expanded EM). With `Q` held at `I`, EM from a principal-components start ended 214 nats below the independent-series null on a two-factor panel. A row whose `A` is not stable takes no part of the step.

**The level of the factors.** Adding a constant to a factor, and taking the loadings times that constant from the intercepts, leaves every `μ + Λ f` as it was. Only the factors' pull toward their mean tells the two apart. After `T` rows it fixes a factor's mean to about `1 / ((1 − φ) √T)` at a VAR coefficient `φ`: 50 times worse than a series' own mean at `φ = 0.98`, and not at all for a random walk. The one-step forecast does not need it. So the model fixes the level by a rule instead of estimating it. Each M-step puts the origin at the factors' weighted mean over the learned rows. It moves the statistics, the filter and the intercepts together, so no prediction changes.

Two outputs follow from this convention. `factor<j>` reports the post-target filtered common factor after observing the row's target columns, measured relative to the factor's weighted mean over learned rows. That includes `ModelBank.predict(df)` when target columns are supplied (filtering without mutating state); when target columns are omitted in `ModelBank.predict(df)` or all targets on the row are null, `factor<j>` falls back to the one-step-ahead pre-target factor. Under a short `half_life`, a persistent factor reads as its distance from its recent mean. The `intercept` in `coef` is `ȳ_i − λ_iᵀ f̄_i`, matching each series's weighted mean when every row observes it. Setting `fit_intercept=False` holds both levels at 0 for already-centered series.

**Each series' variance.** `h_i` is the share of a series' own observation in its fitted value, so `e_i / (1 − h_i)` is the error of predicting it from the other series and the past. `V_i − H_i` counts the residual degrees of freedom left to the series' variance, and `R_i / (V_i − H_i)` is the root of the variance's score equation. EM's own step moves toward the same root, but ever more slowly as the variance nears 0, and it never leaves 0. It is taken only where no degree of freedom is left.

**One wild value.** A regression on a constant and the factors leaves a series no more than its spread about its own mean, so each step holds `R_i` to `M_i`. Without that, one value of 1e6 on one series left it a variance far too large. At a half-life of 50 rows, the other seven series' squared error was then up to 2.8 times the true filter's from the 100th to the 500th row after it. Held, it was 1.02 to 1.13 times over four panels, and 1.01 to 1.03 after that. On clean streams the bound was never met. It is read once the spread has as many degrees of freedom as the residuals, `V_2i / V_i ≤ H_i` with `V_2i` the sum of the series' squared weights. A series back after a long absence has a spread near 0 on its first rows, which is not its variance. The same condition turns the bound off on a panel with more series than `r` times the Kish count of its rows. There a value of 1e6 costs up to 1.3 times the error over 10 to 30 half-lives (the worst seen was 1.6), and nothing after. The rows just after a wild value are still predicted badly. Clip or null such values before the model reads them if those rows matter.

**A heavy row.** A row's weight is its share of every mean and sum. One far heavier than the rest together becomes the fit: its level, no loadings, until later rows outweigh it.

**When the loadings change.** Without a `half_life` the statistics average the old loadings with the new ones, and a persistent factor makes that worse. We changed every loading halfway through 6,000 rows of eight series, and scored the last 1,500 rows against the filter at the true parameters. At a coefficient of 0.98 the squared error was 1.43 to 2.17 times the filter's with no decay, and 1.005 to 1.023 times with `half_life=500`.

**After a long gap.** A gap on the clock decays every statistic by `0.5 ** (gap / half_life)`. Decay alone moves no fit, but past some 30 half-lives nothing is left beside the first row after the gap. One row shows no loadings, so its M-step would take them to near zero, where EM stays. So a step's decay stops where Kish's count of the rows held, the new row among them, would fall under `K`, the count a start is first tried on, or under the count already held if that is smaller. `K` is one more than the parameters of a series' equation, or of a factor's in the VAR if that is more. The stop applies only once the model has started with estimated parameters. While the start buffers rows, and with `params` given, decay is taken whole.

```math
d \leftarrow \max(d, f), \qquad \frac{(f V + w)^2}{f^2 V_2 + w^2} = \min\left(K, \frac{V^2}{V_2}\right), \qquad V_2 = \textstyle\sum w^2
```

All the old rows then weigh `√K − 1` of one new row, 0.73 of it with one factor, so a few new rows decide the fit again. We simulated ten panels of eight series and one factor, at a half-life of 50 rows. After a gap of 10 to 900 half-lives, the median squared error was 1.10 times the true filter's over the next 49 rows and 1.02 over the 250 after those. After that it was 1.015, as with no gap. With the decay taken whole, a gap of 60 half-lives cost 3.6 and 2.3 times the filter's error over the same rows, and after one of 200 the factor never came back. Gaps of up to 5 half-lives never met the stop there, and evenly spaced rows of equal weight never do. `weight_sum` stops with the statistics.

**The start.** Online EM from loadings near zero does not find the factors, since zero loadings are a fixed point. So the first rows are buffered and fitted by batch EM (each E-step a filter and Rauch-Tung-Striebel smoother over the buffer) from the principal components of the buffer's correlation. A fit must converge: the standardized series' log-likelihood moves by under `1e-6` of itself within 500 iterations, `DynamicFactorMQ.fit`'s rule. It then goes on trial (below), and the model starts once the fit's predictions of the rows after it have beaten each series' own mean and variance. The first try comes once Kish's count of the buffered rows passes the parameters of one series' equation or of the VAR's; each later one once the rows seen have doubled. A try whose buffer does not span the series is withheld `not_identified` unfitted: its standardized rows' Gram is not positive definite, and EM there drives a series' variance to its floor. A converged fit whose VAR is not stable is withheld `on_bound`. One that leaves some series' variance four residual degrees of freedom or fewer is withheld `series_fitted_exactly`. There the filter's weight for that series, `1 / σ²_i`, has no finite variance, and in practice a factor has been spent on that one series.

**The trial.** A fit always explains the rows it was fitted to better than independent series do, and with about as many rows as parameters it does so by a wide margin. So a fit is judged on the rows after it. It runs on them as a started model would, unreported (`withheld_reason` reads `not_identified`), and each row multiplies the evidence by

```math
\left(\frac{q_t}{p_t}\right)^{\min\left(1,\; w_t \sum_{s<t} \omega_s / \sum_{s<t} \omega_s^2\right)}
```

where `q_t` is the row's density under the fit's one-step prediction, and `p_t` its density when each series is predicted from its own past alone: Student's t about its own mean, with its own variance. The power sets the row's weight `w_t` against the mean weight of the rows before it, each counted at its weight, with `ω_s` their weights decayed to this row. A row of less weight than that shows less, and under a `half_life` a heavy row stops holding the later ones down once it has decayed. The `j`-th fit adds `1 / (j(j+1))` to the evidence and goes on with what the earlier ones showed. At `1000` the buffer is fitted once more, the last row included, and that fit starts the model. Where it fails one of the conditions above, the fit on trial, which passed them, starts it.

If the series are independent and normal, the evidence is on average no more than 1 on every row. By Ville's inequality it then reaches 1,000 on at most 0.1% of streams, however long the stream runs, and for any weights, decay or nulls that do not depend on the series' values. A likelihood-ratio test on the fitted rows has its level only as the rows grow.

- **Heavy tails and outliers.** No bound is proved for series that are not normal. In simulations of 1,000 rows, with 5 to 20 series on 1 or 2 factors, equal or random weights, and none or a fifth of the values null, Student's t on 3 degrees of freedom started on at most 0.1% of streams too. Rare large outliers start more: 2.8% of streams (11 of 400) with 2% of the values at 20 standard deviations, and 0.5% with 1% at 10. Of streams whose every value is 1 or -1, 0.67% started within 160 rows. An outlier widens the variance each series is predicted with, and on the ordinary rows after it the fit gains on that. Clip or null outliers first.
- **Rows that depend on each other.** The test compares against series whose rows are independent, so a start says that the fit predicts better than the series' means, not that the series share a factor. We simulated eight independent autoregressions of coefficient 0.9, which share nothing. The model started on all 150 streams, half of them by row 41, and its one factor followed one of the series. The squared error over all eight was 0.90 times that of their running means (the median stream), 0.27 for the series the factor followed, and at most 1.07 for any series. At a coefficient of 0.5 it also started on all 150, half by row 180, at 0.975 times. Independent series that share one changing volatility started on 133 of 150, and gained nothing (1.002 times). To see whether a factor is common, read the loadings in `coef`: a factor that loads on one series is that series' own.

**A total beside its parts.** A series that is the sum of others, or a copy of one, is fitted exactly by the factors. Its variance goes to 0, and the filter would read the factors from that series alone. Such a panel never starts, and `withheld_reason` stays `series_fitted_exactly` however many rows come. Leave the total out of `targets` and sum the parts' predictions. Leave a copy out. The same reason on the first rows of an ordinary panel passes with more rows; if it stays and no series is a sum or a copy, give fewer `factors`.

A near copy, one that differs from another series by a little noise, may start. The two share all of the noise that the factors do not explain, which is a factor of its own. On six simulated panels of five series and a copy with noise of standard deviation 0.01, one factor left the five series' squared error at 1.11 to 1.49 times the true filter's. `n_factors=2` left it at 1.00 to 1.03 times, and leaving the copy out at 1.00.

**The smoother.** With `smooth_lag = L`, each learned row runs the Rauch-Tung-Striebel recursion back over the last `L` learned rows and writes the factors of the row `L` back, given every row up to this one, with that row's clock in `smoothed_for`. A break (`gap_cap`, a session) starts the filter again at the stationary distribution and empties the smoother; the estimate is kept.

#### Example

**Read two factors from eight series.**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Eight series on two factors of a VAR(1).
rng = np.random.default_rng(3)
n, r, rows = 8, 2, 3_000
lam = rng.normal(0, 0.8, (n, r))
f = np.zeros(r)
ys = []
for _ in range(rows):
    f = 0.6 * f + rng.standard_normal(r)
    ys.append(lam @ f + rng.normal(0, 0.5, n))
# The panel saved as parquet, one column a series.
cols = {f"y{i}": np.array(ys)[:, i] for i in range(n)}
pl.DataFrame(cols).write_parquet("panel.parquet")

# The filtered factors on every row, the smoothed ones five rows later.
model = rp.spec.dynamic_factor("d", targets=list(cols), n_factors=2, smooth_lag=5)
out = pl.scan_parquet("panel.parquet").rheon.fit_predict([model]).collect()
d = out["d"].struct.unnest()
print(d["withheld_reason"].drop_nulls().unique().sort().to_list())
print(d.select("factor0", "factor1", "smoothed_factor0").null_count().row(0))
```

```text
['below_warm_rows', 'not_identified', 'series_fitted_exactly']
(26, 26, 30)
```

The first factors are on the twenty-seventh row. At the start's first try, five rows did not span the eight series. At its next, ten rows left some series' variance four residual degrees of freedom or fewer. The fit on twenty rows went on trial, and six rows later its predictions had passed the test. The smoothed factors follow five learned rows later.

#### Notes

**Reference parity.** At given `params`, the predictions and filtered factors are statsmodels' `DynamicFactor(endog, k_factors, factor_order, exog=ones).filter(params)` to `1.3e-15`, with 10% of values missing at random. The smoothed factors are its `.smooth(params)` over the rows so far, at the lag, to `4.4e-16`. Four panels were estimated without decay over 3,000 rows: 10 series and 2 factors; 20 and 3; 8 and 2 at order 2; 12 and 1. On each, the one-step predictions' mean squared error over the last 1,000 rows was within 0.3% of `DynamicFactorMQ.fit()`'s in-sample one, which reads each row with parameters fitted to every row. It was within 0.3% of the true parameters' filter too. A persistent factor is followed as closely: on eight series with one factor of coefficient 0.98, 0.99 or 1 (a random walk), 6,000 rows and three seeds each, the squared error over the second half was at most 1.003 times that filter's. The factors are identified only up to a rotation, so loadings are compared through the common component `Λ f`.

**Approximation.** Online EM reads filtered moments where batch EM reads smoothed ones, each row's at the parameters it was filtered at. The idiosyncratic errors are independent noise, not autoregressions (`DynamicFactorMQ`'s `idiosyncratic_ar1`).

**State footprint.** The parameters take `8 (nr + 2n + r²p)` bytes and the filter `8 (m + m²)`. The weights take `8 (n + 2)`, the statistics `8 ((m + 1)² + n (2r + 6 + r(r + 1)/2) + 1)` and the smoother `8 L (m + m² + 3)`. At `n = 100`, `r = 3`, `p = 2` that is about 20 KB, bounded by the shape whatever the stream's length.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
