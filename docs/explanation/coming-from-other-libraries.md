<!-- kind: explanation -->
# Coming from other libraries

Switching to rheon from scikit-learn, statsmodels, arch, river, or Polars window expressions requires four small shifts in how you structure data and fitting. Each migration table maps familiar classes and calls to their rheon counterparts, followed by two runnable streaming parity recipes.

## Four shifts in mental model

Most tabular modeling libraries assume an in-memory matrix with uniform row spacing and one estimator per object. rheon inverts four defaults so models run continuously in bounded memory on event streams:

1. **Every row is predicted before it is learned.** Instead of calling `.fit(X, y)` on a historical split and `.predict(X_test)` afterward, one `.rheon.fit_predict(...)` pass emits strictly out-of-sample predictions on every row before folding that row into state ([Why every prediction is out-of-sample](out-of-sample.md)).
2. **Decay follows a clock rather than row counts.** Irregular timestamps use `clock=`, `half_life=`, and a required `gap_cap=` so quiet stretches never wipe history and bursts never dominate ([Time and decay](time-and-decay.md)).
3. **One model bank replaces manual estimator loops.** One `ModelBank` fits every spec, group, and grid point in a single Rust pass. See [Fit one model per group](../how-to/fit-one-model-per-group.md) and [Grids, instances, and slots](grids-and-instances.md).
4. **Queries stream lazily from disk.** Reading with `pl.scan_parquet` and writing with `sink_parquet` keeps RAM proportional to active model state rather than dataset length. See [Chunk invariance and streaming](chunk-invariance-and-streaming.md) and [Bound a run's memory](../how-to/bound-memory.md).

## Coming from scikit-learn

**rheon replaces scikit-learn's offline estimators and `partial_fit` loops with exact streaming solves and shared-Gram grids.** For the 100,000-row throughput and drifting-data comparison against `SGDRegressor.partial_fit`, see [rheon against scikit-learn](against-scikit-learn.md).

Use this mapping when moving common scikit-learn estimators into a model bank:

| scikit-learn | rheon counterpart | key difference |
|---|---|---|
| `Ridge` / `LinearRegression` | [`rp.spec.ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) or [`rls`](../models/regression.md#rls--recursive-least-squares) | matches `numpy.linalg.lstsq` with `half_life=float("inf"), ridge=0.0`; adds clock decay, constraints, and shared-Gram grids |
| `Lasso` / `ElasticNet` | [`rp.spec.lasso`](../models/regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) or [`rp.gram.lars_path`](../GRAM.md#choosing-columns-on-the-lasso-path) | solves a full penalty path online and chooses the active penalty from out-of-sample error |
| `HuberRegressor` | [`rp.spec.huber`](../models/regression.md#huber--robust-regression) | tracks a streaming robust scale (`huber_scale="mad"`) with an optional initial refit (`huber_refit_rows`) |
| `QuantileRegressor` | [`rp.spec.quantile`](../models/regression.md#quantile--robust-regression) or [`expectile`](../models/regression.md#expectile--expectile-regression) | targets conditional quantiles or asymmetric expectiles without materializing a linear program over all rows |
| `SGDRegressor.partial_fit` | [`rp.spec.sgd`](../models/regression.md#sgd--stochastic-gradient-descent) or [`pa`](../models/regression.md#pa--passive-aggressive-regression) | learns row by row inside Rust chunks so chunk boundaries never change predictions |
| `LogisticRegression` (L1/L2) | [`rp.spec.ftrl`](../models/regression.md#ftrl--online-logistic-regression) or [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) (`family="binomial"`) | `ftrl` gives `O(k)` sparse steps; `glm` takes second-order Newton steps |
| `IsotonicRegression` | [`rp.spec.isotonic`](../models/regression.md#isotonic--a-monotone-function-of-one-feature) | maintains a monotone pool-adjacent-violators fit online or over a hard window |
| `KernelRidge` | [`rp.spec.krls`](../models/forecasting-and-trees.md#krls--online-kernel-regression) | matches `KernelRidge` over an exact sliding window or bounds dictionary size via ALD sparsification |
| `KMeans` / `MiniBatchKMeans` | [`rp.spec.kmeans`](../models/clustering.md#kmeans--exponentially-weighted-k-means) | seeds on `warm_rows` and applies split-merge moves to track moving clusters |
| `GaussianMixture` | [`rp.spec.gmm`](../models/clustering.md#gmm--a-gaussian-mixture-by-online-em) | initializes via offline EM until components separate, then runs online EM |
| `PCA` / `IncrementalPCA` | [`rp.spec.pca`](../models/covariance-and-moments.md#pca--streaming-principal-components) or [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) (`pca=`) | `pca` keeps `O(r * k)` state and withholds unseparated components (`not_separated`) |
| `StandardScaler` | `standardize=True` on specs, or [`rp.ops.ewm_mean`](../WINDOWS.md) / `ewm_std` | strictly causal scaling on prior rows, preventing future mean or variance leakage |
| `GridSearchCV` | list parameters on specs (`ridge=[...]`, `half_life=[...]`) + [`rp.eval.grid_search`](../CALIBRATION.md) | solves every ridge penalty from one shared Gram and evaluates sequentially in bounded memory |

## Coming from statsmodels and arch

**rheon brings classical econometric regressions, time-series models, robust standard errors, and conditional volatility into a single causal stream.** With decay off (`half_life=float("inf")`), least-squares models match their full-sample counterparts. Turning on a finite `half_life` lets parameters adapt as regimes shift.

Use this mapping when moving analyses from `statsmodels` or `arch`:

| statsmodels / arch | rheon counterpart | key difference |
|---|---|---|
| `OLS` / `WLS` | [`rp.spec.ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) (`ridge=0.0`, `weight=`) | exact match with decay off; adds per-group isolation and warm-up gates |
| `RLM` (HuberT) | [`rp.spec.huber`](../models/regression.md#huber--robust-regression) | streaming IRLS with MAD scale and initial refit buffer |
| `QuantReg` | [`rp.spec.quantile`](../models/regression.md#quantile--robust-regression) | streaming conditional quantile regression across groups |
| `GLM` (Poisson, Gamma, Binomial, Tweedie) | [`rp.spec.glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) | per-row Newton steps with optional initial IRLS refit (`refit_rows`) |
| `AutoReg` | [`rp.spec.ar`](../models/forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past) | matches `AutoReg` with decay off; resets lag buffers cleanly across clock breaks |
| `VAR` (Granger tests, IRFs) | [`rp.spec.vector_ar`](../models/forecasting-and-trees.md#vector_ar--a-vector-autoregression-with-granger-tests) | joint multi-target VAR with per-row Granger tests and `bank.vector_ar()` impulse responses |
| `SARIMAX` | [`rp.spec.sarima`](../models/forecasting-and-trees.md#sarima--seasonal-arima-estimated-online) | conditional-likelihood startup with automatic unit-root checks (`on_bound`), then recursive estimation |
| `Holt` / `ExponentialSmoothing` | [`rp.spec.holt`](../models/forecasting-and-trees.md#holt--holts-linear-trend) | level, trend, and additive or multiplicative seasons along a clock |
| Newey-West HAC, HC0, HC2, clustered SEs | `emit_robust_se=True` + `robust_se_types` + `horizon_rows` / `session` | computed in one pass alongside coefficients ([Check a coefficient's standard error](../how-to/check-standard-errors.md)) |
| `arch_model` (GARCH, GJR, EGARCH, FIGARCH) | [`rp.spec.garch`](../models/volatility-and-distributions.md#garch--how-large-will-the-next-return-be) | supports normal, Student-t, and skewed-t innovations with likelihood startup and per-row steps |
| `DCC` | [`rp.spec.dcc`](../models/volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row) | symmetric or asymmetric dynamic conditional correlations over GARCH-standardized returns |

## Coming from river

**rheon shares river's single-pass out-of-sample discipline while executing over columnar Rust chunks instead of row-by-row Python dictionaries.** Moving from per-row Python dicts to Polars chunks eliminates interpreter overhead, enables exact Cholesky Gram solves alongside `O(k)` gradient steps, and adds native irregular clocks, embargoes, and multi-spec banks.

Use this mapping when porting a river pipeline:

| river | rheon counterpart | key difference |
|---|---|---|
| `linear_model.LinearRegression` | [`rp.spec.ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) or [`sgd`](../models/regression.md#sgd--stochastic-gradient-descent) | `ewridge` solves normal equations exactly with no learning rate; `sgd` provides an `O(k)` step baseline |
| `linear_model.LogisticRegression` | [`rp.spec.ftrl`](../models/regression.md#ftrl--online-logistic-regression) or [`sgd`](../models/regression.md#sgd--stochastic-gradient-descent) (`loss="logistic"`) | supports L1 sparsity, clock decay, and multi-group isolation |
| `linear_model.PARegressor` | [`rp.spec.pa`](../models/regression.md#pa--passive-aggressive-regression) | closed-form PA-I/PA-II steps with optional box and sum constraints |
| `tree.HoeffdingTreeRegressor` / `Classifier` | [`hoeffding_tree_regressor`](../models/forecasting-and-trees.md#hoeffding_tree_regressor--incremental-regression-tree) / [`hoeffding_tree_classifier`](../models/clustering.md#hoeffding_tree_classifier--incremental-classification-tree) | enforces a strict per-group `max_state_bytes` cap so tree growth stays bounded |
| `anomaly.HalfSpaceTrees` | [`rp.spec.half_space_trees`](../models/bandits-anomalies.md#half_space_trees--streaming-half-space-trees-anomaly-detection) or [`random_cut_forest`](../models/bandits-anomalies.md#random_cut_forest--robust-random-cut-forest-anomaly-detection) | weight-scale-invariant mass profiles that learn feature bounds from the first window by default; `random_cut_forest` adapts continuously with optional shingling |
| `stats.Mean` / `Var` / `EWMean` / `Quantile` | [`ewm_moments`](../models/covariance-and-moments.md#ewm_moments--moments-to-any-order-lagged-or-not), [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments), [`tdigest`](../models/volatility-and-distributions.md#tdigest--where-do-this-columns-quantiles-stand), [`ddsketch`](../models/volatility-and-distributions.md#ddsketch--how-large-are-this-columns-quantiles-and-tails) | tracks full covariances, higher-order moments, and accuracy-bounded quantiles in one pass |
| `cluster.KMeans` / `DenStream` | [`rp.spec.kmeans`](../models/clustering.md#kmeans--exponentially-weighted-k-means) / [`micro`](../models/clustering.md#micro--density-based-clustering-any-shape) | adds split-merge cluster recovery (`kmeans`) and arbitrary-shape micro-clusters (`micro`) |
| `for x, y in stream.iter_pandas(df):` | `pl.scan_parquet(...).rheon.fit_predict(specs)` | streams Arrow chunks directly into Rust threads with chunk-invariant results and portable saved state |

## Coming from Polars window and ewm expressions

**Keep native Polars expressions for stateless row math and fixed calendar aggregations, and switch to `.rheon.with_windows` when windows must stream in bounded memory along irregular clocks.** Native Polars `.rolling_*()` and `.ewm_*()` calls over `.over("group")` materialize grouped history in memory, lack `gap_cap` and `session_gap` clock policies, and cannot save and resume state across daily files.

Use this guide to pick between native Polars and `rp.ops.*` ([WINDOWS.md](../WINDOWS.md)):

| task | native Polars | `lf.rheon.with_windows` + `rp.ops.*` |
|---|---|---|
| stateless column transforms (`log`, ratios, lags) | use `with_columns(...)` directly | not needed |
| calendar bar summaries on an in-memory frame | `group_by_dynamic(...)` | use [`rp.stream.bars`](../how-to/aggregate-ticks-into-bars.md) for count, volume, or imbalance bars in bounded RAM |
| irregular-clock EWMA with gap clamping | `ewm_mean_by` (no `gap_cap` or `session_gap`; materializes groups) | `rp.ops.ewm_mean(..., half_life=..., window_size=...)` with `clock=`, `gap_cap=`, `session=` |
| streaming variance, quantiles, and ranks | `rolling_var_by`, `rolling_quantile_by`, `rolling_rank` | `rp.ops.ewm_var`, `ewm_quantile`, `rolling_rank`, and cross-group `cross_rank` in bounded memory |
| forward-looking targets without future leakage | manual reverse-sort + join (error-prone on ties and gaps) | `rp.ops.ewm_mean(..., reverse=True)` inside `targets=` paired with mandatory `embargo >= window_size` |
| resuming window features across daily files | re-read overlapping lookback files manually | pass `save_state=` and `load_state=` directly to `.rheon.with_windows` ([Resume a window run](../how-to/resume-a-window-run.md)) |

## Two runnable parity recipes

Both recipes stream lazily from Parquet with `pl.scan_parquet` and run directly against rheon.

### Match full-sample least squares, then track a drifting slope

With `half_life=float("inf")` and `ridge=0.0`, `ewridge` matches `numpy.linalg.lstsq` to machine precision on a stationary stream. Switching to a finite `half_life` lets the same spec track a slope shift in real time while cutting out-of-sample error:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate a stationary stream and a drifting-slope stream, then write to Parquet.
rng = np.random.default_rng(42)
n = 2_000
t = np.arange(n, dtype=float)
x0, x1 = rng.standard_normal((2, n))
y_stat = 0.5 + 2.0 * x0 - 1.5 * x1 + 0.2 * rng.standard_normal(n)
slope = np.where(t < 1_000, 1.0, 3.0)
y_drift = 0.5 + slope * x0 - 1.5 * x1 + 0.2 * rng.standard_normal(n)
pl.DataFrame({"t": t, "x0": x0, "x1": x1, "y_stat": y_stat, "y_drift": y_drift}).write_parquet("parity.parquet")

# Compare numpy.linalg.lstsq against streaming ewridge with decay disabled.
ols_coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), x0, x1]), y_stat, rcond=None)
exact = rp.spec.ewridge("exact", targets=["y_stat"], features=["x0", "x1"], half_life=float("inf"), ridge=0.0)
bank = rp.ModelBank([exact])
bank.fit(pl.scan_parquet("parity.parquet"))
rheon_coef = bank.coef("exact")["coef"].to_numpy()
print(f"matches lstsq within 1e-12: {bool(np.max(np.abs(rheon_coef - ols_coef)) < 1e-12)}")
print("rheon coef:", [round(float(c), 4) for c in rheon_coef])

# Contrast infinite half-life against half_life=100 on the drifting slope.
drift_specs = [
    rp.spec.ewridge("static", targets=["y_drift"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=float("inf")),
    rp.spec.ewridge("local", targets=["y_drift"], features=["x0", "x1"], clock="t", gap_cap=5.0, half_life=100.0),
]
tail = pl.scan_parquet("parity.parquet").rheon.fit_predict(drift_specs).collect().tail(500)
for name in ("static", "local"):
    mse = float((tail[name].struct.field("resid_y_drift") ** 2).mean())
    x0_coef = float(tail[name].struct.field("coef")[-1][1])
    print(f"{name:6}: last-500 MSE {mse:.4f}, final x0 coef {x0_coef:.3f}")
```

```text
matches lstsq within 1e-12: True
rheon coef: [0.5026, 1.9989, -1.491]
static: last-500 MSE 1.3293, final x0 coef 2.030
local : last-500 MSE 0.0397, final x0 coef 2.994
```

On the stationary target, streaming `ewridge` matches `numpy.linalg.lstsq` within `1e-12`. Once the `x0` slope jumps from `1.0` to `3.0`, the infinite-memory fit stalls near `2.030` (MSE `1.3293`), whereas `half_life=100.0` tracks the new slope to `2.994` (MSE `0.0397`).

### Run windows, regression, volatility, and covariance in one pass

Combining a streaming EWMA feature with `ewridge`, `garch`, and `ew_cov` normally requires wiring four separate libraries together. One chained Polars query runs all four causally in a single pass over Parquet:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 2,500 rows with correlated features and GARCH(1,1) return shocks.
rng2 = np.random.default_rng(7)
m = 2_500
f0 = rng2.standard_normal(m)
f1 = 0.6 * f0 + 0.8 * rng2.standard_normal(m)
z = rng2.standard_normal(m)
eps, h = np.empty(m), np.empty(m)
h[0] = 0.05 / (1.0 - 0.10 - 0.85)

# Generate conditional variance dynamics and write the synthetic stream to Parquet.
for i in range(m):
    if i > 0:
        h[i] = 0.05 + 0.10 * eps[i - 1] ** 2 + 0.85 * h[i - 1]
    eps[i] = np.sqrt(h[i]) * z[i]
ret = 0.2 * f0 + 0.1 * f1 + eps
pl.DataFrame({"t": np.arange(m, dtype=float), "f0": f0, "f1": f1, "ret": ret}).write_parquet("multi.parquet")

# Chain a streaming EWMA feature into a bank running regression, volatility, and covariance together.
clock = dict(clock="t", gap_cap=5.0)
multi_specs = [
    rp.spec.ewridge("reg", targets=["ret"], features=["f0_ema", "f1"], half_life=250.0, **clock),
    rp.spec.garch("vol", targets=["ret"], vol="garch", **clock),
    rp.spec.ew_cov("cov", features=["f0_ema", "f1", "ret"], stats=["corr"], half_life=250.0, **clock),
]
last = (
    pl.scan_parquet("multi.parquet")
    .rheon.with_windows(f0_ema=rp.ops.ewm_mean("f0", half_life=20.0), **clock)
    .rheon.fit_predict(multi_specs)
    .collect()
    .tail(1)
)

# Read out-of-sample predictions from all three models on the final row.
pred = float(last["reg"].struct.field("pred_ret")[0])
cond_vol = float(np.sqrt(last["vol"].struct.field("var_ret")[0]))
corr_f0_f1 = float(last["cov"].struct.field("corr_f0_ema_f1")[0])
print(f"reg pred_ret: {pred:.4f}")
print(f"vol cond_vol: {cond_vol:.4f}")
print(f"cov corr(f0_ema, f1): {corr_f0_f1:.4f}")
```

```text
reg pred_ret: -0.2600
vol cond_vol: 0.9249
cov corr(f0_ema, f1): 0.1659
```

Every output column aligns row for row on the same clock, ready to sink directly to Parquet or save into a multi-stage checkpoint ([Checkpoint a pipeline of stages](../how-to/checkpoint-a-pipeline-of-stages.md)).
