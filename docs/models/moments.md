<!-- kind: reference -->
# Moments and correlation

Sixteen models summarize distributions, moments, dependence, volatility, and data quality across columns without fitting a regression target. `ew_cov`, `pca`, `ewm_moments`, `deco`, `spectral`, `dist_fit`, `realized`, `power_variation`, `tdigest`, `ddsketch`, and `dependence` emit statistics on every row strictly from pre-row state. Running means, spreads, correlations, and `rho` therefore feed downstream models without leakage. Row-level diagnostics such as `mahal`, principal-component scores, `u`, and `loglik` evaluate the current row against that pre-row state. `marginal`, `rcov`, and `audit` write only `weight_sum` on each row (unless `audit` enables `distinct_precision`) and expose their full tables from bank state or when groups close. `garch` and `dcc` track conditional return variances and dynamic correlations row by row. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

### `ew_cov` — exponentially weighted moments

*API:* [`rheon.spec.ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) — *Rust:* [`ewcov.rs`](../../crates/rheon-core/src/ewcov.rs) — *Outputs:* [fields](../OUTPUTS.md#ew_cov)

Exponentially weighted moments, covariances, correlations, partial correlations, Mahalanobis distances, and principal components across feature columns.

Use `ew_cov` whenever you need per-row out-of-sample means, spreads, correlations, principal components, or Mahalanobis distances across a moderate number of columns. Each row takes one `O(k²)` step for `k` columns, whereas Polars expressions require `O(k²)` separate passes over the dataset for pairwise exponentially weighted correlations. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) to screen thousands of features against a few targets, [`deco`](#deco--one-correlation-for-the-whole-matrix) for a single matrix-wide equicorrelation, and [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise) for noise-robust realized covariance per block.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov), and output fields in [OUTPUTS.md](../OUTPUTS.md#ew_cov). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`ew_cov` maintains the weighted mean `m`, centered second moment `C` (weighted mean of `(x − m)(x − m)ᵀ`), accumulated weight `W`, and sum of squared weights `Q`. It uses Welford's centered recursion because raw moments (`E[x xᵀ] − m mᵀ`) lose precision when column means sit far from zero. Factor `c` applies Bessel's correction using the Kish effective count `n = W² / Q`, matching Polars' `ewm_var` under its default (`bias=False`). Passing `bias=True` returns `C` directly (matching Polars' `bias=True` and `ddof=0`), while correlations stay unchanged because `c` cancels. Precision matrix `P` (evaluated pre-row) backs `partial_corr`, `mahal`, and `loglik`, with fading scale `s` on `precision_prior`. `raw_cov` reports uncentered second moments `C + m mᵀ` (divided by `W`, independent of `bias`), and both `raw_cov` and `loglik` accept one or more columns. Each lag `ℓ` in `lags` maintains `C_ℓ` using deviations from pre-row means:

```
W' = λW + w      Q' = λ²Q + w²      a = λW / W'      b = w / W'      δ = x − m      (a + b = 1)
m' = m + b·δ     C'ᵢⱼ = a·Cᵢⱼ + a·b·δᵢδⱼ
c = W² / (W² − Q)       (1 under bias=True)
varᵢ = c·Cᵢᵢ     covᵢⱼ = c·Cᵢⱼ     raw_covᵢⱼ = Cᵢⱼ + mᵢmⱼ     corrᵢⱼ = Cᵢⱼ / √(CᵢᵢCⱼⱼ)
Σ_reg = c·(C + s·precision_prior·I)      P = Σ_reg⁻¹      s = 1 on the first row, s' = a·s on each row after
partial_corrᵢⱼ = −Pᵢⱼ / √(PᵢᵢPⱼⱼ)      mahal = √(δᵀ P δ)      loglik = −½(k ln 2π + ln|Σ_reg| + δᵀ P δ)
C_ℓ' = a·C_ℓ + a·b·(x_t − m)(x_{t−ℓ} − m)ᵀ      the co-moments' a and b, so lag 0 would be C exactly
```

See *Bias* in the docstring's Notes for steady-state values of `c` at half-lives of `20` and `2` rows.

#### Example

**Track a shifting correlation at the speed set by `half_life`.** Here the true correlation between `a` and `b` jumps from `0.2` to `0.8` at row `2,000`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate two series whose true correlation jumps from 0.2 to 0.8 at row 2,000.
rng = np.random.default_rng(1)
n = 4000
rho = np.where(np.arange(n) < 2000, 0.2, 0.8)                 # correlation step change at row 2,000
a, e = rng.standard_normal((2, n))
pl.DataFrame({"a": a, "b": rho * a + np.sqrt(1 - rho**2) * e}).write_parquet("pair.parquet")

# Track pairwise correlation with a 200-row half-life.
mv = rp.spec.ew_cov("mv", features=["a", "b"], half_life=200.0, stats=["corr"])   # 200-row half-life (no clock)
out = pl.scan_parquet("pair.parquet").rheon.fit_predict([mv]).collect()
corr = out["mv"].struct.field("corr_a_b")
for row in (1999, 2200, 2400, 3999):                         # before jump, +1 and +2 half-lives, and end
    print(f"row {row}: corr {corr[row]:.2f}")
```

```text
row 1999: corr 0.20
row 2200: corr 0.49
row 2400: corr 0.68
row 3999: corr 0.80
```

One half-life past the jump, `corr` closes half the gap (`0.49`), and after two half-lives it closes roughly three quarters (`0.68`). Shorter half-lives react faster with higher variance.

#### See also

Guides:

- Flag multivariate outliers with `mahal` and `mahal_quantiles` in [Flag joint outliers](../how-to/flag-joint-outliers.md).
- Track scheduled principal components via `pca`, `pca_every`, and `max_rows_between_pcas` in [Track principal components](../how-to/track-principal-components.md).
- Detect lead-lag structure with `lags` and `"lag_corr"` in [Find which series leads](../how-to/find-which-series-leads.md).

Related models and state inspection:

- [`ewridge`](linear.md#ewridge--exponentially-weighted-ridge-regression): linear regression built on the same running co-moments.
- [`ew_class`](clustering.md#ew_class--gaussian-classification-on-ew_cov-moments) and [`hmm`](regimes.md#hmm--which-regime-are-we-in): supervised and unsupervised Gaussian models over these moments.
- [Keeping a covariance invertible: four words](clustering.md#keeping-a-covariance-invertible-four-words): how `precision_prior` and `shrinkage` compare with other covariance regularizers.
- [`marginal`](#marginal--every-pairs-moments-kept-in-the-state): pairwise moments scaled to thousands of features.
- [`bank.gram()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.gram): read stored moments directly from bank state.

#### Notes

**Reference parity.** Every row matches pandas' `ewm(halflife=...)` mean, variance, covariance, and correlation from the preceding row within `1e-12` under either `bias` setting (for zero-centered columns). Under a hard window, means and covariances match NumPy's weighted moments inside the window within `1e-12`, and `pc0_var` matches `numpy.linalg.eigh` within `1e-9` relative error.

**Streaming speed versus Polars in-memory windows.** Under `window_size`, Polars' `df.rolling("t", period="3h").agg(...)` with matching exponential weights and `c` reproduces `ew_cov` within `1e-12` ([Forget rows past a window](../how-to/forget-rows-past-a-window.md)). However, Polars recomputes each window from scratch (`O(n × window)`), whereas `ew_cov` runs in `O(n)`—measuring `24×` faster on a `74`-row window and `1,100×` faster on a `4,680`-row window. See *Against Polars* in the docstring's Notes for exact weighting details.

### `pca` — streaming principal components

*API:* [`rheon.spec.pca`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca) — *Rust:* [`streampca.rs`](../../crates/rheon-core/src/streampca.rs) — *Outputs:* [fields](../OUTPUTS.md#pca)

Streaming principal components updated one row at a time in memory linear in feature count.

Use `pca` to track top directions, explained variances, and per-row projections when `k` is too large to maintain a `k x k` covariance matrix per group. State takes `8 (2 + 3k + qk + 2q)` bytes for `k` features and `q` tracked directions (plus one guard direction when budget allows). For `2,000` columns and `12` components, that is `256,224` bytes versus `16 MB` for `ew_cov`. For a few hundred columns or fewer, [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca` computes exact eigenvectors of the full covariance matrix and supports hard windows.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca), and output fields in [OUTPUTS.md](../OUTPUTS.md#pca).

#### The update

All three algorithms track weight `W`, squared weight sum `Q`, mean `m`, and covariance trace `tr` without ever forming `C`. Letting `a = λW / W'`, `b = w / W'`, and `d = x - m`, the implicit covariance follows `C' = a C + a b d d'`:

- **`svd`** (default): decayed row-by-row incremental SVD (the streaming counterpart of scikit-learn's `IncrementalPCA`). The `q` directions scaled by `sqrt(a)` times their singular values are orthogonalized pairwise alongside `sqrt(a b) d`, retaining the `q` longest vectors. Exact whenever data rank is at most `q`.
- **`ccipca`**: candid covariance-free incremental PCA updating each variance-scaled eigenvector `v' = a v + a b (u . e) u` while deflating the residual vector across components in order.
- **`oja`**: Oja's stochastic rule updating `V` by `eta (V d) d'` with `eta = learning_rate b / tr'`, followed by sequential orthonormalization.

#### When a component is written

An eigenvector tied with a neighboring eigenvalue is unidentifiable because any rotation within their subspace fits equally well. Component `j` therefore emits only when it passes Anderson's (1963) likelihood-ratio separation test against both adjacent eigenvalues. At Kish's effective count `n`, `(n - 1) ln(((l + m)/2)^2 / (l m))` must exceed `9.21` (99th percentile of chi-squared with two degrees of freedom) times `1 + κ`. For elliptical distributions with kurtosis `κ` (Muirhead and Waternaux 1980), estimating `κ` from pooled fourth moments `Σ m4 / (3 Σ l²)` (floored at normal) calibrates false separation rates. On tied multivariate `t(5)` streams, the unscaled test falsely opened on `13` to `15%` of `4,000` draws, while the scaled test held near `1%`. No fixed row floor is needed: early rows wait naturally while `n` is small, and genuine ties remain withheld with `withheld_reason = "not_separated"`.

Unlike `"svd"` and `"ccipca"`, `"oja"` tracks variances along moving vectors with effective rate `c/t` (`c = learning_rate / tr` per unit variance). Directions converge faster than sampling noise shrinks only when `c` times the gap to a neighbor exceeds `1/2`. Below that threshold, convergence lag mimics an eigenvalue gap. Across `20` features with variances `4, 4, 1, ...` at default gain (`4 · 3/26 = 0.46`), tied components leaked on `3` of `8` seeds. `"oja"` therefore additionally requires `learning_rate · gap / tr > 1/2` against each neighbor (otherwise emitting `"not_separated"`). High-dimensional streams with smaller gap-to-trace ratios require a larger `learning_rate`.

#### Checked against

Every method is validated against standard offline or incremental references:

- **`svd` vs scikit-learn's `IncrementalPCA.partial_fit`** (row by row, no decay): components, `explained_variance_`, and `explained_variance_ratio_` agree within `7.0e-13 rad` and `5.4e-13`.
- **`svd` vs scikit-learn's `PCA` and scipy's `eigh`** (all directions kept, decay-weighted): agree within `1.4e-14 rad` and `3.3e-13`.
- **`ccipca` and `oja`**: match explicit NumPy implementations to rounding, and match `PCA` subspaces over ten `20,000`-row seeds within `0.0045 rad` (no decay) and `0.0082` (`half_life=2,000`, worst seed).

#### See also

Exact dense principal components:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca`: exact eigendecomposition of the full covariance matrix, including under hard windows.

### `ewm_moments` — moments to any order, lagged or not

*API:* [`rheon.spec.ewm_moments`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments) — *Rust:* [`ewm_moments.rs`](../../crates/rheon-core/src/ewm_moments.rs) — *Outputs:* [fields](../OUTPUTS.md#ewm_moments)

Exponentially weighted or hard-window moments, cross-moments, cumulants, and lagged autocovariances to arbitrary order.

Use `ewm_moments` to monitor higher-order distributional shape and serial dependence—skewness, kurtosis, cumulants, co-skewness across columns, or lagged autocovariances and autocorrelations—using named moment terms. Every field is computed strictly before learning the row so it can serve as an out-of-sample feature, in fixed state bounded by the requested terms, lags, and window. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for full mean, covariance, and correlation matrices across many columns, and use [`rp.ops.ewm_moments`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_moments) ([WINDOWS.md](../WINDOWS.md)) to compute a single moment term as an inline Polars window column.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments), and output fields in [OUTPUTS.md](../OUTPUTS.md#ewm_moments). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each entry in `terms` maps an output name to column legs and integer powers. For example, `{"m3": {"x": 3}}` defines the third moment of `x`, `{"xy2": {"x": 1, "y": 2}}` a cross-moment, and `{"ac1": {"x": 1, "x@1": 1}}` the lag-1 autocovariance. Letting `ω_t` be row `t`'s cumulative decayed weight, `W = Σ ω_t`, and `z_t` the vector of legs:

```
mean           m    = Σ ω_t z_t / W
central        μ_a  = Σ ω_t (z_t − m)^a / W          (a, the powers over the legs)
raw            μ'_a = Σ ω_t z_t^a / W
standardized   s_a  = μ_a / Π_j μ_{2e_j}^(a_j/2)     (a skew, a kurtosis, a correlation)
cumulant       κ_p  = μ_p − Σ_{j=2..p−2} C(p−1, j−1) κ_j μ_{p−j}     (one leg)
```

State holds `W`, means `m`, centered moments `c_a = μ_a` for all required sub-orders, and weight-power ratios `r_k = Σ ω_t^k / W^k` (`1 / r_2` is Kish's effective count). Each row merges via Pébay's centered recurrence:

```
W' = λW + w      a = λW / W'      b = w / W'      d = z − m
c'_a = Σ_{β ≤ a} C(a, β) a c_{a−β} (−b d)^β  +  b (a d)^a      (c_0 = 1, c_1 = 0)
r'_k = a^k r_k + b^k      m' = m + b d
```

Because every product scales with deviations rather than raw levels, a series centered at `1e6` with unit spread preserves full fourth-moment precision where raw power sums lose every digit. Decay scales only `W`, leaving moments unchanged across idle gaps. Under `bias=False`, orders `2` through `4` apply Rimoldini's exact unbiased weighted corrections (matching scipy's `kstat`, `skew(bias=False)`, and `kurtosis(bias=False)` at equal weights). Lags pair each row with the row `k` learned rows back (or on a clock, the latest row at or before `t − k` within `lag_tolerance`), centering pairs on their own weighted means. Hard windows merge exact block summaries rather than subtracting exiting rows, avoiding catastrophic cancellation.

#### Example

**Track skewness, kurtosis, and lag-1 autocorrelation simultaneously on a stream.** Here `g` is Gamma(4) (true skewness `1.00`, kurtosis `4.50`) and `ar` is AR(1) with true lag-1 autocorrelation `0.60`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a Gamma(4) column (skew 1, kurtosis 4.5) and an AR(1) column (phi = 0.6).
rng = np.random.default_rng(5)
n = 50_000
e, ar = rng.standard_normal(n), np.zeros(n)
for t in range(1, n):
    ar[t] = 0.6 * ar[t - 1] + e[t]                            # true lag-1 autocorrelation 0.6
frame = pl.DataFrame({"g": rng.gamma(4.0, size=n), "ar": ar})    # true skew 1.0, kurtosis 4.5

# Track skewness, kurtosis, and lag-1 autocorrelation with a 10,000-row half-life.
model = rp.spec.ewm_moments(
    "shape",
    terms={"skew": {"g": 3}, "kurt": {"g": 4}, "ac1": {"ar": 1, "ar@1": 1}},
    kind="standardized",
    half_life=10_000.0,
)
last = rp.ModelBank([model]).fit_predict(frame)["shape"][-1]
print(f"skew: true 1.00, found {last['skew']:.2f}")
print(f"kurtosis: true 4.50, found {last['kurt']:.2f}")
print(f"lag-1 autocorrelation: true 0.60, found {last['ac1']:.2f}")
```

```text
skew: true 1.00, found 0.99
kurtosis: true 4.50, found 4.43
lag-1 autocorrelation: true 0.60, found 0.60
```

A `10,000`-row half-life corresponds to roughly `29,000` effective observations (`2 · 10,000 / ln 2`), with fourth-order kurtosis naturally showing the largest sampling variance.

#### See also

Walkthroughs and related models:

- [Track exponentially weighted moments](../how-to/track-exponentially-weighted-moments.md): end-to-end guide to higher-order, cross-column, and lagged moments, Kish delta-method standard errors, and hard windows.
- [`rp.ops.ewm_moments`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_moments): single-term Polars window operator weighting each row by held duration like `rp.ops.ewm_var`.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): full pairwise means, covariances, correlations, and principal components.
- [`audit`](#audit--what-a-streams-columns-hold): single-pass column summary of tails and lag correlations across the full stream.

#### Notes

**Reference parity.** With unit weights and no decay, terms match scipy's `moment`, `skew`, `kurtosis`, and `kstat` within `1e-12`, and order-`(1, 1)` lagged terms match NumPy's `cov(x[k:], x[:-k], bias=True)`. With decay and weights, values match NumPy weighted averages of the same products. On row windows, they match Polars' `rolling_skew` and `rolling_kurtosis`.

**Autocorrelation centering convention.** `ewm_moments` centers each lagged leg on its own paired-row mean, differing from statsmodels' `acf` (which uses whole-series mean and variance) by a few thousandths on AR series. `ew_cov`'s `lag_corr` uses pre-row stream means and stream variance—a third convention that differs by roughly `4e-2` at lag `2` on an AR(1) series.

### `marginal` — every pair's moments, kept in the state

*API:* [`rheon.spec.marginal`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal) — *Rust:* [`marginal.rs`](../../crates/rheon-core/src/marginal.rs) — *Outputs:* [fields](../OUTPUTS.md#marginal)

Pairwise exponentially weighted moments between every feature and every target, stored in bank state and read back as a Polars table.

Use `marginal` to screen hundreds or thousands of features against a few targets in one streaming pass. Each `(feature, target)` pair maintains a two-column [`ew_cov`](#ew_cov--exponentially-weighted-moments), taking `O(p·T)` per row for `p` features and `T` targets instead of `O((p + T)²)` for full joint covariance. Prefer `ew_cov` for joint covariance among a small set of columns, and [`ewridge`](linear.md#ewridge--exponentially-weighted-ridge-regression) or [`lasso`](linear.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) for multivariate regression.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal). Rows emit only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#marginal)), while [`bank.marginal()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal) extracts the full pairwise table (see its docstring for every column definition). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

Five optional features extend the pairwise screen (the first two add columns to the table):

| setting | what it adds |
|---|---|
| `lags`, with `serial_rule` | lagged pair moments, serial-correlation-adjusted effective sample counts, and lead-lag correlations |
| `bins` | target moments binned across feature quantiles to capture nonlinear relationships missed by correlation |
| `window_size` | pairwise moments restricted to a hard window |
| `feature_moments="shared"` | one shared feature mean/variance across all targets, matching exact per-pair results whenever targets share non-null rows |
| `shards` | multi-threaded horizontal sharding of one wide spec with bit-identical results at any thread count |

When a group closes, `bank.closed_groups()` writes pairwise summaries in `pair_*` list columns (such as `pair_split_gain`), using nested lists for per-pair vector metrics like `pair_lag_corr_xx` and `pair_bin_n` (`lag_corr_*` and `bin_*`).

#### The update

Each `(feature j, target t)` pair keeps its own `m_x`, `S_xx`, and `S_xy` over rows where `y_t` is present, alongside target-level `m_y` and `S_yy`. On each present-target row, with pre-row target weight `W_t` and squared weight sum `Q_t`:

```
W'_t = λW_t + w        a = λW_t / W'_t        b = w / W'_t        Q'_t = λ²Q_t + w²
S'_yy = a·S_yy + a·b·(y_t − m_y)²             S'_xx = a·S_xx + a·b·(x_j − m_x)²
S'_xy = a·S_xy + a·b·(x_j − m_x)(y_t − m_y)    m' = m + b·(value − m)      for m_y and each m_x
n_kish = W_t² / Q_t
```

Here `value` stands for `y_t` (stepping `m_y`) or `x_j` (stepping `m_x`), with every deviation measured against pre-row means. A null target decays `W_t` by `λ` and `Q_t` by `λ²` without changing moments, while any null feature skips the row.

At unit weights spaced by `Δclock`, `n_kish` approaches `(1 + λ)/(1 − λ)`. Under `bin_stat="huber"`, each bin maintains location `m` and Huber weight `Ω`. With threshold `c`, set by `bin_huber_delta` (default `1.345`) times pre-row target robust scale `σ_t`, and deviation `e = y − m`:

```
ω = w·min(1, c/|e|)      Ω' = λΩ + ω      m' = m + (ω/Ω')·e
```

Because `m` is the weighted mean under weights `ω`, its fixed point is the exact bin Huber M-location. Each row shifts it by at most `c·w/Ω' = c·w/(λΩ + ω)` (at most `1/λ` times `c·w/Ω` under decay). See the docstring's update equation for `feature_moments="shared"`.

#### Example

**Screen 500 features in one pass and rank by `|t_stat|`.** Here only five features drive `y`, and all five rise straight to the top:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 500 features where only 5 carry nonzero loadings on y.
rng = np.random.default_rng(2)
n, p = 2000, 500
x = rng.standard_normal((n, p))
y = x[:, [7, 42, 99, 250, 401]] @ np.array([0.5, -0.4, 0.3, 0.3, -0.2]) + rng.standard_normal(n)   # 5 true features
features = [f"f{j}" for j in range(p)]
pl.DataFrame(x, schema=features).with_columns(y=y).write_parquet("screen.parquet")

# Screen all 500 (feature, target) pairs in one pass and inspect the top 6 by |t_stat|.
screen = rp.spec.marginal("screen", targets=["y"], features=features, half_life=float("inf"))   # equal weight per row
bank = rp.ModelBank([screen])
bank.fit(pl.scan_parquet("screen.parquet"))                  # accumulate state only
table = bank.marginal("screen").sort(pl.col("t_stat").abs(), descending=True)
for r in table.head(6).iter_rows(named=True):
    print(f"{r['feature']}: corr {r['corr']:+.2f}, t_stat {r['t_stat']:+.1f}")
```

```text
f7: corr +0.40, t_stat +19.2
f42: corr -0.34, t_stat -16.0
f250: corr +0.23, t_stat +10.7
f99: corr +0.23, t_stat +10.6
f401: corr -0.19, t_stat -8.5
f275: corr -0.07, t_stat -3.1
```

The five active features rank first in coefficient order, while the largest noise column (`f275`) reaches `t_stat = −3.1`. Such extremes are typical across `495` independent trials, making `t_stat` a ranking statistic rather than a multiple-testing p-value.

#### See also

Guides:

- Rank pairs by `t_stat`, adjust for autocorrelation with `lags` and `serial_rule`, and inspect `split_gain` or `bin_stat="huber"` in [Screen features against a target](../how-to/screen-features-against-a-target.md).
- Restrict screening to recent data with `window_size` in [Forget rows past a window](../how-to/forget-rows-past-a-window.md).
- Parallelize one wide spec across cores using `shards` in [Split one wide spec across threads](../how-to/use-more-cores.md#split-one-wide-spec-across-threads).

Related models and methods:

- [`bank.marginal()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal): retrieve the pairwise table and column definitions.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): joint covariance using identical pairwise arithmetic.
- [`huber`](linear.md#huber--robust-regression): Huber weighting mirrored by `bin_stat="huber"`.
- [`lasso`](linear.md#lasso--lasso-path-its-penalty-chosen-as-it-runs): joint sparse feature selection.

#### Notes

**Shared feature moments for multi-target speed (`feature_moments="shared"`).** When all targets are present on every row, sharing one mean and variance per feature across targets cuts memory below half while producing bit-identical tables. At `20,000` pairs and ten targets, shared mode runs `2.7×` faster (measured 2026-09-29 over `4,000` rows, best of five runs of `crates/rheon-core/examples/marg_bench.rs`). When targets have missing entries, `var_x` and covariance centering reflect all rows—valid only under missingness independent of feature values. Shared mode supports `lags` and refuses `window_size`.

**Huber bins (`bin_stat="huber"`), initial refit (`bin_refit_rows`), and spike recovery.** A bin's first observation is evaluated against target location `m_t` and winsorized to `m_t ± c`, while spikes on a target's first two rows (before `σ_t` exists) enter unclipped. Because early outliers can bias one-pass bins, `bin_refit_rows` refits initial rows once to convergence. Measured against statsmodels' exact bin M-location (`16` bins, `20`-scale spikes, no decay, worst bin of worst of `50` streams, in target scales):

| spikes | after 2,000 rows: one pass / refit | after 20,000 rows: one pass / refit |
|---|---|---|
| 5% | 0.36 / 0.005 | 0.03 / 0.001 |
| 12% | 1.29 / 0.015 | 0.23 / 0.004 |
| 20% | 3.5 / 0.14 | 1.0 / 0.057 |

Against statsmodels' `estimate_location` (`HuberT(1.345)` at target MAD, `20,000` rows, `16` bins, no decay, `50`-scale spikes, worst across ten streams), one-pass `"huber"` (`bin_refit_rows=0`) already dominates the sample mean:

| spikes | `"huber"`, one pass alone, against the exact estimate | the mean against it |
|---|---|---|
| none | 0.0006 | 0 |
| 1% | 0.0010 | 0.45 |
| 5% | 0.0016 | 1.51 |
| 12% | 0.030 | 2.95 |

Adding the `500`-row refit lowered worst error across `50` streams to `7.7e-16`, `3.0e-4`, `1.2e-3`, and `3.1e-3` scales across those four spike rates. On `2,000` rows (`125` per bin), one-pass error reached `0.013` at `1%` and `0.37` at `5%`, driven by second-row spikes. Stepping over Huber weight `Ω` rather than raw weight `W` yields exponential recovery `E(n) = E₀·exp(−c·n/(Ω₀E₀))` from an initial spike `E₀` at weight `Ω₀`. Error drops within one scale `σ` in `(Ω₀E₀/c)·ln(E₀/σ)` rows (`27`, `101`, and `381` rows for `10`, `30`, and `100`-scale spikes with unit weights and fixed `σ`). By contrast, stepping over `W` caps each row's pull at `c·w/W`, so `n` rows recover at most `c·ln n` (`13` scales in `20,000` rows). That leaves `30`- and `100`-scale spikes `17` and `87` scales off after `20,000` rows. At `16` bins (`100` to `10,000` features, `1` to `10` targets), `"huber"` runs at `0.75` to `0.9×` mean-bin throughput with `20%`–`33%` larger saved state.

**Serial-correlation rules and hard-window lag centering.** `serial_rule="geometric"` fits `ρ(l) = φˡ` and sums `2φ_xφ_y/(1 − φ_xφ_y)` in closed form (ideal for sparse lags). `"truncated"` suits dense lags, and `"bartlett"` applies linear weights `1 − l/(L + 1)` up to maximum lag `L` to damp noisy long lags. Under a hard window, lag moments center on each series' initial value for exact truncation and recenter on window means at readout. Centering directly on running means leaked historical offsets into the window and produced lag correlations of `22`, outside `[−1, 1]`.

**Reference parity.** Every pair's means and variances match a two-column `ew_cov(bias=True)` bit for bit, and `cov`/`corr` agree within floating-point rounding (`(a·b·dx)·dy` versus symmetric `(a·b·dy)·dx`). Pairwise `corr` matches pandas' `ewm(halflife=...).corr` within `1e-12` relative error, and hard-window moments match NumPy weighted moments. See the docstring's Notes for AR(1) effective-count checks, Huber bin parity against statsmodels, and hard-window lags against statsmodels' `acf`.

### `deco` — one correlation for the whole matrix

*API:* [`rheon.spec.deco`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco) — *Rust:* [`deco.rs`](../../crates/rheon-core/src/deco.rs) — *Outputs:* [fields](../OUTPUTS.md#deco)

Engle and Kelly's dynamic equicorrelation summarizing an entire feature correlation matrix with a single running correlation.

Use `deco` (Engle & Kelly) to track the average co-movement of many series in `O(m)` per row instead of `O(m²)`. It collapses the `m(m−1)/2` pairwise correlations of `m` series into one *equicorrelation* (`rho`), or one correlation per block and block pair when `blocks` is supplied. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) when you need individual pairwise correlations.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco), and output fields in [OUTPUTS.md](../OUTPUTS.md#deco). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each row is standardized against pre-row means and variances, `ζ_i = (x_i − m_i)/√v_i`, with sums `S₁ = Σ ζ_i` and `S₂ = Σ ζ_i²` taken over the `n` standardized features. The single-row estimate `u` follows Engle and Kelly's equation 20 (mean off-diagonal product divided by mean square), bounded in `[−1/(n − 1), 1]` (Lemma 2.3). Across two blocks `A` and `B`, the cross-block ratio is `u_AB`:

```
u    = A / V,       A = (S₁² − S₂) / (n(n − 1)),   V = S₂ / n
u_AB = C / √(V_A·V_B),   C = S₁_A·S₁_B / (n_A·n_B)
```

Because `u` is a single-row ratio, its expectation is biased toward `0`—reading `1/3` for a true `0.6` on two series and ~`0.41` for many series—regardless of matrix width or half-life. The reported correlation `rho` therefore averages numerator and denominator separately before dividing once, using weights `α` and `β` under `"linear"`:

```
W' = λW + w,  b = w/W',  Ā' = Ā + b·(A − Ā),  V̄' = V̄ + b·(V − V̄)
"ew":      ρ = Ā / V̄
"linear":  N' = (1 − α − β)·Ā' + α·A + β·N,   D' = (1 − α − β)·V̄' + α·V + β·D,   ρ = N / D
```

The `"ew"` dynamic equals the exponentially weighted Gaussian maximum-likelihood equicorrelation (Lemma 2.4). The `"linear"` dynamic runs a DCC-style recursion targeted at the exponentially weighted means `Ā` and `V̄`. Both wait until the standardizer exceeds five effective rows (ensuring finite fourth moments of standardized inputs). See *The clock*, *The standardizer's warm-up*, and *Departures from the paper* in the docstring's Notes for how gaps, weights, and `(1 - alpha - beta)` intercepts work.

#### Example

**Track matrix-wide average correlation in `O(m)` per row.** Here ten series jump from pairwise correlation `0.2` to `0.6` at row `2,000`, and `deco` matches the mean of all `45` pairwise `ew_cov` correlations:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 10 series whose common pairwise correlation jumps from 0.2 to 0.6 at row 2,000.
rng = np.random.default_rng(3)
n, m = 4000, 10
rho = np.where(np.arange(n) < 2000, 0.2, 0.6)                 # true pairwise correlation step change
common, own = rng.standard_normal(n), rng.standard_normal((m, n))
names = [f"s{i}" for i in range(m)]
pl.DataFrame(dict(zip(names, np.sqrt(rho) * common + np.sqrt(1 - rho) * own))).write_parquet("ten.parquet")

# Run O(m) deco alongside O(m^2) ew_cov over the same 10 columns.
eq = rp.spec.deco("eq", features=names, half_life=100.0)
pairs = rp.spec.ew_cov("pairs", features=names, half_life=100.0, stats=["corr"])
out = pl.scan_parquet("ten.parquet").rheon.fit_predict([eq, pairs]).collect()
# Compare deco's rho against the mean of all 45 pairwise correlations.
level = out["eq"].struct.field("rho")
mean_corr = out["pairs"].struct.unnest().select(pl.mean_horizontal(pl.selectors.starts_with("corr_"))).to_series()
for row in (1999, 3999):
    print(f"row {row}: truth {rho[row]:.1f}, deco's rho {level[row]:.2f}, the mean of ew_cov's corr {mean_corr[row]:.2f}")
```

```text
row 1999: truth 0.2, deco's rho 0.19, the mean of ew_cov's corr 0.19
row 3999: truth 0.6, deco's rho 0.59, the mean of ew_cov's corr 0.60
```

`deco` matches the full pairwise average (`0.19` and `0.59`) while scaling linearly with the number of columns.

#### See also

Guides and related models:

- Read `u` and `rho`, configure `blocks`, and exclude constant columns in [Track the average correlation](../how-to/track-the-average-correlation.md).
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): full pairwise correlation matrix in `O(m²)` per row.
- [`corrchange`](regimes.md#corrchange--has-the-correlation-structure-changed): formal tests for structural changes in correlation.

#### Notes

**Unbiased `rho` versus attenuated `u`.** On five series, `u` averages `0.130` for true `0.2` and `0.379` for true `0.6`, whereas `rho` averages `0.198` and `0.607` at `half_life=100`. See [`deco`: an equicorrelation that moves](../REGIMES.md#7-deco-an-equicorrelation-that-moves) for full benchmarks.

**Reference parity.** The `"ew"` level matches scipy's weighted Gaussian MLE over the window, and `"linear"` matches averaging the full `n × n` DCC recursion (reducing bit-identically to `"ew"` when `alpha` and `beta` equal `0`). `loglik` matches the exact dense Gaussian log-density of the implied equicorrelation matrix. See *Departures from the paper* in the docstring's Notes for the omitted alternative row estimate.

### `rcov` — a block's realized covariance, robust to noise

*API:* [`rheon.spec.rcov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov) — *Rust:* [`rcov.rs`](../../crates/rheon-core/src/rcov.rs) — *Outputs:* [fields](../OUTPUTS.md#rcov)

Block-level realized covariance of feature returns, robust to microstructure noise.

Use `rcov` to estimate return covariance over discrete blocks such as trading days when tick-level bid-ask bounce biases plain realized covariance. Use `kind="preavg"` for asynchronous or noisy observations, and use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for exponentially weighted per-row moments.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov). `rcov` requires `group` (identifying each block) and `group_close`, and refuses `half_life` and `lam` because closing a block resets memory. Per-row output emits only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#rcov)). Each finished block's estimate appears in `bank.closed_groups()`. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each return vector `x` accumulates lag cross-products within its active block, and closing the block computes the estimator selected by `kind`. In `"kernel"`, `Gamma_h` sums lag-`h` cross-products up to bandwidth `H` using Parzen weights `k`, with noise-to-variance ratio `xi² = omega2 / iv_sparse`. In `"preavg"`, returns are pre-averaged over `k_n` rows using tent weights `g` scaled by `theta` (default `1`), yielding `rcov_n` terms with finite-sample constants `psi1` and `psi2` (limiting to `1` and `1/12`). For a block of `n` returns and expected length `block_rows`:

```
"plain":    sum_j x_j x_jᵀ
"kernel":   K = sum_{h=−H}^{H} k(h/(H+1))·Gamma_h      Gamma_h = sum_j x_j x_{j−h}ᵀ,   Gamma_{−h} = Gamma_hᵀ
            H = ceil(c*·xi^(4/5)·n^(3/5)),  c* = 3.5134, unless bandwidth= fixes it
"preavg":   Ybar_i = sum_{j=1}^{k_n−1} g(j/k_n)·x_{i+j}      g(x) = min(x, 1 − x)
            MRC = n / rcov_n / (psi2·k_n) · sum_i Ybar_i Ybar_iᵀ
            psd=True:   MRC                                  k_n = ceil(theta * block_rows^0.6)
            psd=False:  (MRC − b·sum_j x_j x_jᵀ) / (1 − b)    k_n = floor(theta * sqrt(block_rows)),  b = psi1 / (2 psi2 k_n^2) → 6 / k_n^2
```

**Strictly causal estimation.** Kernel endpoint jittering averages observations already in state at block close, and cross-products enter `Gamma_h` only after both legs are finalized.

#### Example

**Recover true return correlation under heavy observation noise.** Across 20 blocks of two noisy price series (true return correlation `0.60`), plain realized correlation collapses to `0.29` while the realized kernel recovers `0.59`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20 blocks of two latent prices (return correlation 0.6) observed with additive noise.
rng = np.random.default_rng(4)
blocks, rows = 20, 1000
z = rng.standard_normal((2, blocks * rows))
latent = np.cumsum([z[0], 0.6 * z[0] + 0.8 * z[1]], axis=1)  # efficient prices with 0.6 return correlation
observed = latent + rng.normal(0.0, 0.7, latent.shape)        # add tick-level microstructure noise
pl.DataFrame({
    "block": np.repeat(np.arange(blocks), rows),              # block key (for example, trading day)
    "p1": observed[0], "p2": observed[1],
}).write_parquet("blocks.parquet")

# Compute within-block returns and compare plain vs. realized-kernel estimators.
returns = pl.scan_parquet("blocks.parquet").with_columns(pl.col("p1", "p2").diff().over("block"))   # per-block returns
specs = [
    rp.spec.rcov(kind, features=["p1", "p2"], group="block", group_close="monotone", kind=kind, block_rows=rows)
    for kind in ("plain", "kernel")
]
bank = rp.ModelBank(specs)
bank.fit(returns)
# Average realized correlation across all closed blocks.
for kind in ("plain", "kernel"):
    closed = bank.closed_groups(kind)                        # one summary row per closed block
    corr = closed["rcorr"].list.get(1)                         # packed upper triangle [1, r, 1]
    print(f"{kind}: mean correlation {corr.mean():.2f} over {closed.height} blocks (truth 0.60)")
```

```text
plain: mean correlation 0.29 over 19 blocks (truth 0.60)
kernel: mean correlation 0.59 over 19 blocks (truth 0.60)
```

Because `group_close="monotone"` closes a block when the next block key arrives, `19` of the `20` blocks report while block `19` stays open.

#### See also

Guides and related tools:

- Choose `kind` and inspect block summaries in [Estimate a block's covariance from ticks](../how-to/estimate-a-blocks-covariance-from-ticks.md).
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): exponentially weighted per-row covariance.
- [Align series that tick at their own times](../how-to/align-series-that-tick-at-their-own-times.md): refresh-time alignment via `rp.stream.refresh_time` prior to differencing.
- [`bank.closed_groups()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.closed_groups): extract each closed block's covariance and correlation matrix.

#### Notes

**Reference parity.** `"plain"` matches `n` times `ew_cov(lam=1)`'s uncentered second moment at close bit for bit. The jittered realized kernel matches hfhd's `krvm` on identical jittered prices within `1e-13` of the largest entry across three features. `"preavg"` (`psd=True`) matches hfhd's `mrc(bias_correction=False)` within `1e-13` once conventions align. Prepend a duplicate initial price (matching hfhd's `n + 1` returns to `block_rows = n + 1` and `k_n`) and rescale `(n + 1)/(n − k_n + 3)` to `n/(n − k_n + 2)`. See [`rcov`: three estimators against each block's truth](../REGIMES.md#8-rcov-three-estimators-against-each-blocks-truth) for accuracy benchmarks.

### `audit` — what a stream's columns hold

*API:* [`rheon.spec.audit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit) — *Rust:* [`audit.rs`](../../crates/rheon-core/src/audit.rs) — *Outputs:* [fields](../OUTPUTS.md#audit)

Single-pass data-quality profiler that inspects column distributions, anomalies, and clock hygiene without fitting a predictive model.

Use `audit` before modeling—or alongside live models in the same pass—to spot sentinel codes, frozen feeds, extreme tails, duplicate columns, and clock irregularities. Pass the fitted bank to [`bank.check()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check) for automated diagnostics with actionable remedies, or call `bank.describe()` for compact stats on columns already fed to another model.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit). Without `distinct_precision`, per-row output holds only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#audit)) and [`bank.audit()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.audit) returns the full column table (see its docstring for every column). Setting `distinct_precision` (`8` to `16`) enables a HyperLogLog++ sketch per column (SplitMix64 hashing with HLL++ linear-counting thresholds and empirical bias tables), adding `approx_n_unique` beside `n_unique` in `bank.audit()` and per-row out-of-sample `approx_n_unique_<col>` fields in `fit_predict`. Optional `distinct_window_rows` or `distinct_window_size` (`closed="right"` or `"both"`) restricts only the HLL++ sketch to a sliding window via per-register Pareto frontiers of `(rank, stamp)` pairs, while all other audit counts remain whole-stream. Clock windows read raw clock stamps (gaps exceeding `gap_cap` empty a shorter window, and pooled groups share one clock). `max_state_bytes` (`256 KB` default, `64 MiB` max) caps sketch overhead when omitted and total group state when set, validated upfront and dynamically on sliding windows. Each sliding HLL++ column uses `8 · 2^p` bytes plus heap overhead (`1,024` bytes on rows, `3,072` on clocks) and `48` bytes (rows) or `120` (clocks) per undominated value. That frontier averages `0.74` entries per register at `m` distinct values and rises by `0.5` per doubling, reaching the default cap near `1,500` distinct values on one clock column at `p = 12`. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each incoming value `x` is classified first: nulls, NaNs, `+inf`, `-inf`, and finite magnitudes above `1e100` increment separate counters, and all remaining values are usable. Usable values step central moment sums `M2`, `M3`, and `M4` via Terriberry's recursion (`n` prior usable values) and increment exact value counters (switching to a Misra-Gries summary past `distinct_cap` distinct values). Nothing decays. Zero-weight rows never enter counts, moments, counters, pairs, or clock steps. Because `audit` takes no `weight` column, every row weighs `1`:

```
n' = n + 1      d = x − mean      e = d / n'      t = d·e·n
mean' = mean + e
M4' = M4 + t·e²·(n'² − 3n' + 3) + 6e²·M2 − 4e·M3
M3' = M3 + t·e·(n' − 2) − 3e·M2
M2' = M2 + t
```

#### Example

**Detect a frozen price feed and `-999` sentinel values in one pass.** Here `price` freezes at row `1,200` and `size` injects `-999` every 40th row, while `bank.audit()` measures the counts and `bank.check()` classifies the faults:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a stream with a frozen price after row 1,200 and -999 sentinels in size.
rng = np.random.default_rng(5)
n = 2000
price = 100 + np.cumsum(rng.normal(0.0, 0.1, n))
price[1200:] = price[1199]                                    # feed freezes at row 1,200
size = rng.exponential(1.0, n)
size[::40] = -999.0                                           # sentinel code on 1 in 40 rows
pl.DataFrame({"price": price, "size": size, "flow": rng.standard_normal(n)}).write_parquet("feed.parquet")

# Run audit and print both raw summary metrics and automated check findings.
bank = rp.ModelBank([rp.spec.audit("audit", columns=["price", "size", "flow"])])
bank.fit(pl.scan_parquet("feed.parquet"))
for r in bank.audit().iter_rows(named=True):                  # per-column audit counts
    print(f"{r['column']:>5}: longest run of one value {r['longest_run']}, smallest value {r['min']:g}")
for r in bank.check().iter_rows(named=True):                  # findings ordered by severity
    print(f"{r['severity']}: {r['code']} on {r['column']}")
```

```text
price: longest run of one value 801, smallest value 97.3958
 size: longest run of one value 1, smallest value -999
 flow: longest run of one value 1, smallest value -3.22357
warning: frozen on price
warning: random_walk on price
warning: sentinel on size
info: heavy_tails on size
```

Each finding's `message` explains the impact and links directly to its Polars fix in [DATA-QUALITY.md](../DATA-QUALITY.md).

#### See also

Interpretation and data-cleaning guides:

- [`bank.check()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check): interpret audit counts as actionable findings.
- [DATA-QUALITY.md](../DATA-QUALITY.md): complete catalog of finding codes, model effects, and Polars remedies.
- [Find a duplicated column](../how-to/check-data-quality.md#find-a-duplicated-column) (`pairs=True`) and [read every group as one stream](../how-to/check-data-quality.md#read-every-group-as-one-stream) (`bank.audit(pooled=True)`).

#### Notes

**Reference parity.** Means match NumPy within `1e-14` relative (`1e-12` near `0`), standard deviations match `np.std(ddof=1)` within `1e-10`, and biased skewness and excess kurtosis match scipy within `1e-8` relative. `unit_root_t` matches statsmodels' `adfuller` (constant, zero lags), `autocorr` matches NumPy lag-1 correlation, and median/MAD match NumPy exactly while below `distinct_cap` (and within ~`1%` rank error past the cap). Pairwise correlations match `np.corrcoef` on jointly usable rows within `1e-13` relative both per group and pooled.

### `spectral` — how strong is each cycle?

*API:* [`rheon.spec.spectral`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral) — *Rust:* [`spectral.rs`](../../crates/rheon-core/src/spectral.rs) — *Outputs:* [fields](../OUTPUTS.md#spectral)

Exponentially weighted Fourier and Lomb-Scargle power at specified cycle periods, normalized like scipy's periodogram.

Use `spectral` to monitor known periodicities online—such as daily load cycles, weekly sales rhythms, or vibration harmonics. Every row reports pre-row spectral power at each target period under the spec's `half_life`. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral), and output fields in [OUTPUTS.md](../OUTPUTS.md#spectral). `spectral` takes no `features`.

#### The update

For each frequency `f` (inverse period), clock step `Δ`, weight `w`, and target `x`, let `r = e^{2πi f Δ}` rotate the complex transform:

```
X ← λ·r·X + w·x        U ← λ·r·U + w
A ← λ·A + w            B ← λ·B + w·x        Q ← λ²·Q + w²
P = c·|X − m·U|²·spacing / Q      (density; m = B / A, the weighted mean)
```

Here `X` tracks the exponentially weighted Fourier sum at amplitudes `w·λ^age` referenced to the current clock, and `U` subtracts the weighted mean `m`. Factor `c` equals `1` at zero frequency and Nyquist, and `2` elsewhere. Setting `scaling="spectrum"` emits `c·|X − m·U|² / A²`. Trigonometric evaluations use a deterministic pure-Rust math implementation so states stay bit-identical across platforms. Any session change or gap exceeding `gap_cap` clears the transform because phase continuity breaks across the gap.

**Lomb-Scargle for irregular clocks (`method="lomb_scargle"`).** Computes generalized Lomb-Scargle power—the share in `[0, 1]` of weighted target variance explained by `a·cos + b·sin` (plus a constant when `detrend` is enabled)—requiring no uniform spacing and carrying no Nyquist ceiling. Two extra sums (`V ← λ·r²·V + w`, `S ← λ·S + w·x²`) form `CC = (A + Re V)/2`, `SS = (A − Re V)/2`, and `CS = Im V / 2`. Power returns null until observed phases span enough of a cycle to separate cosine from sine, and matches scipy's `lombscargle(normalize=True, weights=a, floating_mean=detrend)` to `1e-9`.

Because `S − B²/A` cancels digits under large nonzero means, each target anchors its sums once raw squared sums exceed `2^26` times variance (leaving series within ~`8,000` spreads of `0` untouched). Series starting at a large offset anchor immediately to their first value. Series drifting later re-anchor at their current mean and on hard-window refreshes. As a result, series centered at `1e5` or `1e8` with unit spread match scipy on mean-subtracted rows to `1e-9`.

**Hard windows (`window_size`).** Computes exact sliding-window power over rows younger than `window_size` (matching scipy's `periodogram` when decay is off). Rows group into blocks closed by `snapshot_every` and `max_rows_between_snapshots` (every row by default), rotated once onto a reference origin that re-anchors every two windows to avoid repeated rotation drift. Over ten million rows (even with clocks starting near `2^40`), power stays within `1e-12` of the direct sum. Whenever an exiting block's weight, squared weight, or Lomb-Scargle squared sum exceeds `2^25` times the remaining window, the total recomputes cleanly so a billion-scale outlier leaves zero residue upon exit. `closed` and `window_budget` behave like `ewridge`.

#### Example

**Isolate a 24-hour cycle in noisy hourly observations:**

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a 24-row sine wave buried in unit-variance normal noise.
rng = np.random.default_rng(1)
t = np.arange(24 * 60, dtype=float)
y = np.sin(2 * np.pi * t / 24) + rng.standard_normal(t.size)
pl.DataFrame({"y": y}).write_parquet("hourly.parquet")

spec = rp.spec.spectral("s", targets=["y"], periods=[24.0, 10.0], half_life=float("inf"))
out = pl.scan_parquet("hourly.parquet").rheon.fit_predict([spec]).collect()
last = out["s"][-1]
print(f"24 h: {last['power_p0_y']:.1f}, 10 h: {last['power_p1_y']:.1f}")
```

```text
24 h: 684.0, 10 h: 1.4
```

Power at the true `24`-hour period exceeds the off-cycle `10`-hour period by hundreds of times.

#### See also

Related time-series and moment models:

- [`ar`](linear.md#ar--an-autoregression-on-the-targets-own-past): predict a series from its own autoregressive lags.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): running variance without decomposing into cycle periods.

#### Notes

**Reference parity.** On evenly spaced clocks (spacing `0.5`), pre-row power matches scipy's `periodogram(x − m, fs=2, window=a, detrend=False)` (with decay amplitudes `a`) to `1e-9` across arbitrary frequencies, Nyquist, both scalings, and with or without decay. On weighted irregular clocks, it matches the direct NumPy definition to `1e-9`.

### `garch` — how large will the next return be?

*API:* [`rheon.spec.garch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch) — *Rust:* [`garch.rs`](../../crates/rheon-core/src/garch.rs) — *Outputs:* [fields](../OUTPUTS.md#garch)

Online conditional variance estimation across the GARCH family, fitting process parameters one row at a time.

Use `garch` on returns or zero-mean residuals whose magnitude clusters in time, whenever you need a strictly out-of-sample variance estimate before each row arrives (for risk limits, position sizing, or standardized residuals downstream). Each target is modeled independently with its own parameters. Warm-up rows report null until an adaptive start (doubling from `64` rows by default) identifies the volatility process. Afterward, every row reports its conditional variance, its standardized residual, and—at each horizon in `forecast_rows`—both the single-step variance ahead and the cumulative return variance over that span.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.garch), and output fields in [OUTPUTS.md](../OUTPUTS.md#garch). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `half_life` and `lam`, which `garch` refuses because the recursion steps per observation and weights every learned row equally in the likelihood. Optional `features` enter the variance equation as exogenous GARCH-X inputs (described below). Row weights scale likelihood contributions. Rows with weight `0` or a null target emit pre-row fields without advancing lags or learning.

#### The processes

Let `s_t` denote the conditional variance of return `e_t` given prior rows, with standardized residual `z_t = e_t / √s_t`:

```
garch    s_t = ω + α e²_{t−1} + β s_{t−1}
gjr      s_t = ω + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1}
egarch   ln s_t = ω + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1}
figarch  s_t = ω/(1 − β) + Σ_{j=1..M} λ_j e²_{t−j}
         λ_1 = φ − β + d,  λ_j = β λ_{j−1} + δ_j − φ δ_{j−1},  δ_j = d Π_{i=2..j} (i − 1 − d)/i
```

`vol` selects the volatility recursion, defaulting to GARCH(1,1). GJR adds asymmetric leverage so negative returns lift variance more than positive returns of equal size. EGARCH models log-variance directly, keeping variance positive without sign constraints. FIGARCH replaces exponential decay with power-law memory over squared returns truncated at `truncation` lags (default `1,000`). `dist` selects the innovation law: normal, Student's t (learning degrees of freedom `ν`, supported on `garch` and `gjr`), or Hansen's skewed t (learning both `ν` and skew `λ`, supported on `garch`). Pre-sample lags initialize to the `0.94^i`-weighted backcast of the first `75` squared returns.

**Exogenous inputs (GARCH-X).** Optional `features` enter the variance equation as inputs `x_t`, each with its own learned coefficient `π` (up to `8` inputs, unsupported with FIGARCH or variance targeting):

```
garch-X   s_t = ω + π'x_t + α e²_{t−1} + β s_{t−1}                       π ≥ 0, x_t ≥ 0
gjr-X     s_t = ω + π'x_t + α e²_{t−1} + γ 1[e_{t−1} < 0] e²_{t−1} + β s_{t−1}
egarch-X  ln s_t = ω + π'x_t + α (|z_{t−1}| − √(2/π)) + γ z_{t−1} + β ln s_{t−1}
```

Like every model in `rheon`, `garch` reads `x_t` on the same row as the target because features are assumed known beforehand (matching `rugarch`'s `external.regressors`). Lag any prior-period measure such as realized variance before passing it. Under GARCH and GJR, both `π ≥ 0` and `x_t ≥ 0` keep variance positive. Any row with a negative input withholds output (`withheld_reason = "feature_negative"`) and skips learning, matching a null feature. Under EGARCH, both `x_t` and `π` may take any sign. Parameter sensitivities follow the filter recursion driven by each input: `∂s_t/∂π = x_t + β ∂s_{t−1}/∂π`, with EGARCH substituting `β − (α |z| + γ z)/2` for `β`.

#### The update

Each learned row of weight `w_t` steps parameters along the score of its log-likelihood `l_t = log f(z_t) − ½ ln s_t`. The score is `g_t = ½ w ∂ln s_t/∂θ`, where `w = z² − 1` under normal innovations and a bounded influence function under a t, with `∂ln s_t/∂θ` propagated recursively:

```
a_t = w_t / W_t          W_t the weight learned, the start's included
H  ← H + a_t (I_t − H)   I_t = ½ ∂ln s ∂ln sᵀ, or the score's outer product under a t
θ  ← Proj_H(θ + a_t H⁻¹ g_t)
```

`Proj_H` projects onto the admissible parameter set (persistence capped at `1 − 10⁻⁴`) in the metric of `H`. Unlike Euclidean projection—which can move downhill along flat ridges near `α + β ≈ 1`—projection in `H`'s metric preserves ascent. Student's t steps `ln(ν − 2)` so `ν` never crosses `2`.

**EGARCH stability guard.** EGARCH constrains parameters to `0 ≤ α ≤ 1`, `|γ| ≤ 1`, and `0 ≤ β < 1`. Variance stays between `10⁻⁶` and `10⁶` times the `0.94`-weighted (or running) mean square, growing only logarithmically beyond the upper guard so zero-return runs never pin the floor. To keep filter perturbations contracting, the running mean of `ln |β − (α |z| + γ z)/2|` (empirical Lyapunov exponent) stays strictly below `0`, backtracking any violating step. This condition permits news curves with `|γ| > α` where positive shocks lower variance, matching Nelson's model and `arch` wherever `arch`'s fit sits inside the box and contracts. This guard does not prove estimator consistency. Wintenberger's stricter stable-likelihood guard does, but excludes persistent contracting processes with `β` near `1`.

**Warm-up start and convergence.** The initial `warm_rows` rows (or `warm_span` clock span) are fitted by projected Newton from a small grid and replayed to initialize `H`. Without explicit warm-up settings, the first try uses `max(64, next_power_of_two(8 n_free))` rows (`64` without inputs) and doubles on retry, emitting null with `below_warm_rows`. Newton runs to machine precision and accepts a fit once its projected Newton gain inside the bounds is at most `10⁻⁶` nats. That gain is `½ gᵀ M⁻¹ g` in the interior, or the `M`-metric projected step on an active boundary such as `α = 0` in GJR or `α + β` at `1 − 10⁻⁴`. Fits short of that optimum never hand off to online stepping and withhold with `not_converged`.

**Identification gate.** When returns have constant variance, `β` becomes unidentifiable whenever `α = 0` and any fit along that flat ridge is pure noise. A start therefore opens only after passing three checks:

1. **Likelihood-ratio test against constant variance:** `2 (l_fit − l_const)` at Kish's effective count must exceed χ² for the constant-variance restrictions. Those count `2` for `garch` (`α = β = 0`), `3` for `gjr`, `egarch`, and `figarch` (`d = 0`, `φ = β` collapsing to `ω/(1 − β)`), plus `1` per input (`π = 0`). The `0.001` alpha budget is spent as `0.001 / (j (j + 1))` on try `j`, summing to `0.001` across all tries. First-try cuts are `15.2` (2 restrictions), `17.7` (3), and `20.0` (4), rising for 2 restrictions to `17.4` on try `2` and `23.2` on try `10`. Constant-variance Student's t fits obey the same convergence tolerance.
2. **Parameter localization:** Expected-information standard errors at Kish's count must bound each dimensionless parameter (`α`, `β`, `γ`, `γ/2`, `d`, `2/ν`, `λ/2`) within `1 / (2 Φ⁻¹(0.9995)) ≈ 0.152` of its domain width. That keeps a two-sided `99.9%` interval inside the domain. Without inputs, explicit `warm_rows`/`warm_span` starts bound relative errors on `SE(ω)/ω` at `1 / Φ⁻¹(0.90) ≈ 0.78`, shock feedback at `1 / Φ⁻¹(0.99) ≈ 0.43`, and `1 − P` at `2`. Default starts halve those bounds, take a third for t shape, and hold `1 − P` (plus `egarch`'s `α` and `1 − β`) to `1 / Φ⁻¹(0.975) ≈ 0.51`. Looser default bounds left online estimates `2×`–`7×` farther from `arch` at `10,000` and `100,000` rows. Active bounds—persistence at `1 − 10⁻⁴` (seen on BTCUSDT 1-minute closes), `ω` at its floor, or an uninformative input at `π = 0`—are not tested against zero. Very persistent interior processes (`0.999`) may exceed the default `16,372`-row buffer cap under default bounds and start sooner with an explicit `warm_rows`.
3. **Input conditioning (GARCH-X):** With exogenous inputs, collinear or constant features are rejected whenever any Cholesky pivot of the diagonally scaled variance-equation information matrix falls to or below `10⁻¹⁰` of the largest diagonal entry.

Rows failing identification (or all-zero starts) withhold with `not_identified`. Failed tries retain their buffer and retry once the buffer doubles, up to each target's share of `max_state_bytes` (`16,372` rows for one target at `256 KB`, `8,181` each for two). Once full, the buffer slides the latest rows indefinitely without resetting.

**Variance targeting.** Setting `variance_targeting=True` (`vol="garch"`, normal innovations) fixes `ω = v̄ (1 − α − β)` from the running mean square and learns only `α` and `β` using a Huber-clipped score. It requires finite fourth moments and is not more accurate. At persistence `0.98` over `8,000` rows, pre-row predictions lost a mean `3.4` nats to truth versus `2.8` nats with unconstrained `ω`, because `ω` rides on one stream-wide mean.

**State size.** Steady state takes `8 (2k + q + m + n(n + 1)/2 + 9)` bytes per target (`k` variance parameters, `q` inputs `π`, `m` shape parameters, `n` stepped coordinates), plus `512` bytes (`64` residual bins) on EGARCH. That totals `168` bytes for `garch`, `216` for `gjr`, `728` for `egarch`, `208` for `garch` with t, `288` for `garch` with two inputs, and `216 + 8 M` for `figarch` (`8,216` at `1,000` lags). Before handoff, the start buffer uses `16` bytes per row (`+8` per input) up to the target's share of `max_state_bytes`. For `figarch`, the buffer and lag ring never coexist, taking `216 + max(16 rows, 8 M)` bytes (up to `500` warm-up rows at `1,000` lags add zero overhead).

#### Forecasts at horizons

`forecast_rows` requests multi-step variance projections at integer horizons `h` (counting from the current row, so `h = 1` equals `var_<t>`). Each horizon emits the single-step variance `h − 1` rows ahead (`var_h<h>_<t>`) and the cumulative `h`-row return variance (`var_sum_h<h>_<t>`), matching the variance span of an `h`-period option. Passing a dict names horizons directly (e.g., `forecast_rows={"week": 5, "month": 21}` writes `var_month_<t>`). All projections run strictly from pre-row state before learning the current row.

Multi-step recursions replace future squared returns with their projected variances (and half of that for GJR's asymmetric term), matching `arch`'s analytic formula:

```
garch, gjr  f_1 = s_t,  f_h = ω + α f_{h−1} + γ f_{h−1}/2 + β f_{h−1}
egarch      f_h = exp(L_h) Π_{j=1..h−1} M(β^{j−1}),  L_1 = ln s_t,  L_h = ω + β L_{h−1}
            M(c) = E exp(c (α (|z| − √(2/π)) + γ z))
figarch     f_h = ω/(1 − β) + Σ_{j=1..M} λ_j e²_{t+h−1−j},  a forecast for each row at or after t
sum         F_h = f_1 + … + f_h
```

Under GARCH-X, horizon `1` uses `x_t`, and later steps hold inputs at their weighted mean `x̄`. Replacing `ω` with `ω̄ = ω + π'x̄` makes projections revert to the input-adjusted long-run variance.

GARCH and GJR revert geometrically to `ω/(1 − P)` (`P = α + γ/2 + β`). EGARCH uses Nelson's exact closed form under normal innovations, multiplying the exponentiated log-variance by the news MGF `M(c) = e^{−cα√(2/π)} [e^{(cα+cγ)²/2} Φ(cα + cγ) + e^{(cα−cγ)²/2} Φ(cα − cγ)]`. (`arch` estimates this by simulation and agrees within sampling error.) Multi-step projections are not clamped to the single-step filter bounds.

A single compensated pass up to the largest requested horizon populates all horizons with zero extra state. Per-step work is `4` multiply-adds for `garch` and `gjr`, `truncation + 2` for `figarch`, and `164` for `egarch` (five `exp`/`erfc` evaluations counted at `32` each). Any spec exceeding `max_forecast_work` (`2^20` per target per row by default) is refused upfront, capping horizons at `262,144` rows for `garch`, `6,393` for `egarch`, and `1,046` for `figarch` at `1,000` lags.

#### Rows and the clock

**Per-observation recursion.** Lags always refer to the previous learned row regardless of elapsed clock time, so gaps, `gap_cap`, and session boundaries never interrupt the filter. Volatility parameters have no continuous-time duration form: `β` scales the prior observation's variance rather than an elapsed hour. Only warm-up accepts a clock span via `warm_span` (clock units or a duration such as `"1d"` on temporal clocks), warning past half of `max_state_bytes` and refusing at the cap. Multi-step horizons count learned rows rather than clock time. Zero-weight rows do not advance lags and read the same projections as the next learned row.

#### Example

**Recover true GARCH(1,1) parameters online.** Simulate `20,000` returns with `(ω, α, β) = (0.05, 0.08, 0.9)` and inspect the learned coefficients:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 returns from GARCH(1,1) with omega=0.05, alpha=0.08, beta=0.90.
rng = np.random.default_rng(7)
e, s, r = 0.0, 2.5, []
for z in rng.standard_normal(20_000):
    s = 0.05 + 0.08 * e * e + 0.9 * s
    e = np.sqrt(s) * z
    r.append(e)
pl.DataFrame({"r": r}).write_parquet("returns.parquet")

# Fit online: adaptive likelihood start once identified, then one score step per row.
model = rp.spec.garch("g", targets=["r"])
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("returns.parquet"))

# Inspect fitted parameters against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.08, found {coef['alpha']:.2f}")
print(f"beta: true 0.90, found {coef['beta']:.2f}")
```

```text
alpha: true 0.08, found 0.07
beta: true 0.90, found 0.91
```

#### See also

Related volatility and clustering models:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments): fixed-decay running variance without parameter estimation.
- [`hawkes`](regimes.md#hawkes--how-much-does-each-event-excite-the-next): self-exciting clustering of event arrival times rather than return magnitudes.

#### Notes

**First-order parity with `arch`.** As a recursive prediction-error estimator with gain `1/W` from an MLE start, `garch` agrees with `arch`'s full-sample fit to first order. Across `50` simulated `10,000`-row streams per supported form, all parameters fell within `2` of `arch`'s standard errors. Cumulative log-likelihood loss versus `arch`'s path had median `0.9` times its theoretical expectation `(k/2)(ln(n/n₀) + 1)` (worst `2.6×`). By `100,000` rows, median parameter gap shrank to `0.04`–`0.14` standard errors.

**Omitted variants.** GARCH(2,2) (where `arch` splits its two `β` terms ambiguously) and skewed-t GJR (whose persistence reads `E[z² 1(z < 0)]` rather than half of `E[z²]`) are omitted. Student's t on EGARCH or FIGARCH (plus infinite multi-step variance `E e^{c|z|}` under t-EGARCH), APARCH, GED innovations, and conditional mean models remain omitted until validated online against `arch`.

### `dist_fit` — what values will the target take?

*API:* [`rheon.spec.dist_fit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit) — *Rust:* [`dist_fit.rs`](../../crates/rheon-core/src/dist_fit.rs) — *Outputs:* [fields](../OUTPUTS.md#dist_fit)

Exponentially weighted maximum-likelihood distribution fitting per target, reporting out-of-sample quantiles, expected shortfall, probability integral transforms, and log scores.

Use `dist_fit` to track the full distribution of each target rather than just its mean—for risk bands, value at risk (VaR), expected shortfall (ES), and per-row surprise scoring. Supported families are normal, Student's t, Hansen's skewed t, generalized error distribution (GED), Johnson's SU, and normal inverse Gaussian (NIG). Each target is fitted independently, emitting pre-row `loc`, `scale`, requested `quantiles`, lower-tail expected shortfalls (`es_levels`), `pit`, and `log_score` before learning the row.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dist_fit), and output fields in [OUTPUTS.md](../OUTPUTS.md#dist_fit). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features`, which `dist_fit` refuses. Row weights scale likelihood terms. Zero-weight rows emit pre-row fields without advancing clocks or learning. Null targets skip learning while decaying that target's weight, so `min_weight` enforces each target's present-row weight floor.

#### The fit

For each target with row weight `w` and decay `λ = 0.5^(Δ / half_life)` over elapsed clock `Δ`, the normal family tracks weighted moments via Welford's centered mean recursion:

```
W' = λ W + w,   a = λ W / W',   b = w / W'
d  = y − m
m' = m + b d
c' = a c + a b d²
```

This yields the exact weighted normal MLE `loc = m` and `scale = √c` without degrees-of-freedom adjustment, matching `scipy.stats.norm.fit`. Fixing `floc` centers moments on `y − floc` and sets `scale = √(c + m²)`. From `loc`, `scale`, standard normal CDF `Φ`, and density `φ`:

```
q_p       = loc + scale Φ⁻¹(p)
es_α      = E[y | y ≤ q_α] = loc − scale φ(Φ⁻¹(α)) / α
z         = (y − loc) / scale
pit       = Φ(z)
log_score = −ln scale − ½ ln 2π − ½ z²
```

A target withholds all outputs when it has zero weight (`no_weight`), falls below `min_weight` (`min_weight`), or has constant observations giving zero scale (`degenerate_variance`), reporting the cause in `withheld_reason_<t>`.

Individual outputs can exceed floating-point range even when a fit is valid. Examples include normal `log_score` where `½ z²` overflows `f64`, Student's t expected shortfall at `df = 1` (`−∞` tail mean), or extreme quantile levels near `0` or `1`. Such fields emit null with `withheld_reason_<t>` set to `infinite`, while the remaining fields still report. Heavy-tailed families (t, skewed t, Johnson's SU, NIG) decay polynomially or exponentially in `|z|` and keep finite log scores at any magnitude.

Normal-family state takes `32` bytes per target (weight, compensated mean, and second moment) alongside shared weight and clock, independent of stream length or requested levels.

#### Student's t

`family="t"` fits Student's t in `scipy.stats.t` parameterization (`loc`, `scale`, and `df_<t>` after `scale_<t>`), where standard deviation is `scale √(df/(df − 2))` for `df > 2`. The tail parameter steps on `η = 1/df` between `0` (normal) and `1` (Cauchy). With `z = (y − loc)/scale` and `u = η z²`:

```
log f(y) = −ln B(df/2, ½) − ½ ln df − ln scale − ((1 + η)/(2η)) ln(1 + u)
```

Because Student's t has no exact one-pass running moments, the model buffers initial rows (`16` bytes/row) and runs weighted Fisher scoring from the weighted median, MAD, and `η = 0`. The start opens once `ln scale` reaches standard error `≤ 1/4` and the `95%` ellipsoid `χ²_p(0.95) Σω²/W²` lies inside the quadratic trust radius `0.2`. That takes `30`–`40` equal-weight rows (more under heavy tails, fast decay, or uneven weights). Starting from sample moments fails under heavy tails or single outliers. After handoff, the buffer is freed and each row of weight `w` maximizes the exact row log-density regularized by the prior expected information `I` over `θ = (loc, ln scale, η)`:

```
θ' = argmax  w log f(y; θ) − ½ W (θ − θ_prev)ᵀ I(θ_prev) (θ − θ_prev)
```

Solving this proximal step by Newton keeps outliers bounded, whereas a raw score step grows as `z⁴` in `η`. Against scipy's weighted MLE, the online fit stays within `0.2%` in `loc` and `scale` and `0.01` in `η`.

Quantiles, shortfall, `pit`, and `log_score` evaluate the regularized incomplete beta function. Two extra gates withhold unreliable fits:

- **`not_converged`**: withholds all fields while recent rows learned since the last large parameter shift hold under half the total weight or carry a non-zero mean score beyond sampling noise. Under stationary decay, recovery takes one half-life. After a regime change, older rows pull against the new law until they decay out. On `t(4)` returns (`half_life=1,000`), `1.5×`, `2×`, and `4×` scale jumps cleared in `1.6`, `3.5`, and `4.8` half-lives (`3.0`–`3.5` at `half_life=250`), with scipy's decayed MLE within `4%` of the bound.
- **`shape_unidentified`**: withholds tail-dependent fields while a boundary Wald test (`½χ²₀ + ½χ²₁` at `η = 0`) cannot distinguish the tail from normal, still reporting normal-MLE `loc` and `scale`. On genuinely normal `3,000`-row streams, `18` of `20` ended in `shape_unidentified`, signaling that `family="normal"` fits better.

State adds `136` bytes per target beyond the normal state (plus the temporary start buffer).

#### Hansen's skewed t

`family="skewt"` fits Hansen's (1994) skewed t in `arch`'s `SkewStudent` parameterization: `loc` is the mean, `scale` the standard deviation, `df > 2` (`df_<t>`) the tail weight, and `lambda` (`lambda_<t>`, between `−0.99` and `0.99`) the skew. Setting `λ = 0` recovers the symmetric t, while positive `λ` lengthens the right tail. With `z = (y − loc)/scale`:

```
c = Γ((df + 1)/2) / (√(π (df − 2)) Γ(df/2))
a = 4 λ c (df − 2)/(df − 1),    b = √(1 + 3λ² − a²)
x = b z + a,    q = 1 − λ where x < 0, else 1 + λ
log f(y) = ln b + ln c − ln scale − ((df + 1)/2) ln(1 + (x/q)²/(df − 2))
```

Here `x` is a unit-variance split t (left half scaled by `1 − λ`, right half by `1 + λ`), standardized by its mean `a` and standard deviation `b`. Online steps use the same proximal step with closed-form expected information over `θ = (loc, ln s, η, λ)`, where `η = 1/df` runs from `0` to `1/2.05`. Stepping inner scale `s = scale √(1 − 2η)` avoids the near-collinear ridge between `ln scale` and `η` near `df = 2`.

Buffered warm-up starts from normal (`η = λ = 0`) and opens once `ln scale` and `λ` reach standard error `≤ 1/4` inside the trust radius (`40`–`50` equal-weight rows). Moment starts from `λ₀ = 0` drifted near the skew boundary for multiple half-lives. At boundary optima (`|λ| = 0.99`), local information inflates by `1/(1 − |λ|)` and understates error ~`7×`. That previously let `30`-row `t(5)` (`λ = 0.3`) starts lock onto the boundary and stay `not_converged` past `6,000` rows. Boundary starts therefore validate precision via the one-sided `95%` profile-likelihood interval (`χ²₁(0.95)/2` drop), requiring it to sit within `1.96 · 1/4` of the edge and inside the trust radius.

Quantiles, shortfall, `pit`, and `log_score` map onto each half of `x`, and `not_converged` behaves like Student's t. `shape_unidentified` withholds shape fields whenever a joint Wald test of `(η, λ) = (0, 0)` falls below `5.1384`. Because `η = 0` sits on the boundary while `λ = 0` is interior, the null law is `½χ²₁ + ½χ²₂` whose `95%` quantile is `5.1384`. A detected skew with normal tail reports `df = inf`. Against `arch`'s density maximized by scipy, fits stay within `0.5%` of `scale` in `loc`, `2%` in `scale`, `0.011` in `η`, and `0.005` in `λ`. State adds `192` bytes per target plus the start buffer.

#### The generalized error distribution

`family="ged"` fits the generalized error distribution in `scipy.stats.gennorm` form: `loc`, density `scale`, and `nu_<t>` for shape `ν ∈ [0.55, 200]`. Here `ν = 2` is normal, `ν = 1` is Laplace, and standard deviation is `scale √(Γ(3/ν)/Γ(1/ν))`. With `z = (y − loc)/scale`:

```
log f(y) = ln ν − ln 2 − ln scale − ln Γ(1/ν) − |z|^ν
```

Because `|z|^ν` follows a Gamma(`1/ν`) law, scores and expected information have closed forms. Online estimation runs Fisher scoring over `θ = (loc, ln scale, ν)` from a buffered start initialized at `ν = 2`. At `ν ≤ 1`, the cusp at `z = 0` yields a subgradient interval, so updates stopping on the cusp contribute their active first-order subgradient to the convergence check. A Wald test of `ν = 2` (`χ²₁`, threshold `3.8415`) gates shape reporting via `shape_unidentified`. State adds `136` bytes per target.

#### Johnson's SU and the normal inverse Gaussian

`family="johnsonsu"` (`scipy.stats.johnsonsu`) and `family="nig"` (`norminvgauss`) share scipy's `loc` and `scale` conventions, adding skew `γ` and tail `δ` (`gamma_<t>`, `delta_<t>`) for Johnson's SU or tail `a` and skew `b` (`a_<t>`, `b_<t>`) for NIG. Both approach the normal only in the limit (`δ → ∞`, `a → ∞`) rather than at an interior point. Because normal streams have no interior maximum, both families first run a one-sided Jarque-Bera score test (`½χ²₁ + ½χ²₂`, threshold `5.1384`) on weighted moments. Until it rejects, output reports `shape_unidentified` with normal `loc` and `scale`, and buffered starts wait for rejection.

Both step in orthogonalized coordinates `(mean, ln sd, skew, ln tail)` rather than scipy's coupled `(loc, scale, skew, tail)` coordinates, preventing ordinary rows near normality from throwing the fit along a ridge. Neither has closed-form expected information (computed via quadrature), and NIG additionally evaluates quantiles and shortfalls by Gauss-Legendre integration. State adds `288` bytes per target plus the start buffer (capped at the target's share of `max_state_bytes` on normal streams that never reject).

#### Example

**Recover distribution parameters and a 5% quantile online.** Fit a normal model to `20,000` draws from `N(5, 2²)` and inspect the final pre-row output:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate 20,000 draws from N(5, 2^2).
rng = np.random.default_rng(7)
y = 5.0 + 2.0 * rng.standard_normal(20_000)
pl.DataFrame({"y": y}).write_parquet("levels.parquet")

# Fit an exponentially weighted normal distribution with a 5,000-row half-life.
fit = rp.spec.dist_fit("d", targets=["y"], quantiles=[0.05], half_life=5_000.0)
out = rp.ModelBank([fit]).fit_predict(pl.read_parquet("levels.parquet")).unnest("d")

# Inspect the final row's pre-row loc, scale, and 5% quantile.
last = out.row(-1, named=True)
print(f"loc {last['loc_y']:.2f}, scale {last['scale_y']:.2f}, q0.05 {last['q0.05_y']:.2f}")
```

```text
loc 4.99, scale 1.98, q0.05 1.74
```

#### See also

Related moment and volatility models:

- [`ew_cov`](#ew_cov--exponentially-weighted-moments): joint weighted moments and covariances across multiple columns.
- [`garch`](#garch--how-large-will-the-next-return-be): conditional variance driven by volatility clustering rather than a fixed decay.

#### Notes

**Exact parity with weighted two-pass fits.** Normal `loc` and `scale` match statsmodels' `DescrStatsW` with `ddof=0` under irregular clocks, unequal weights, and levels from `0` to `−1,000` within `10⁻¹⁵` relative error.

**Tail misspecification check.** Under `family="normal"`, expected shortfall moves solely with `loc` and `scale`. Heavy-tailed series produce shortfalls beyond the normal formula, which appears diagnostically as excess `pit` values clustered near `0` and `1`.

#### The generalized error distribution

Density details for `family="ged"` (`scipy.stats.gennorm`), with `z = (y − loc)/scale`, mean `loc`, scipy `scale` `s`, and shape `nu_<t>` (`ν = 2` normal, `ν = 1` Laplace). Standard deviation equals `scale · √(Γ(3/ν)/Γ(1/ν))`:

```
f(y) = ν / (2 scale Γ(1/ν)) · exp(−|z|^ν)
```

Fisher scoring updates shape row by row, reporting only once rows learned since the last anchor carry at least half the total weight. After a regime shift under decay, output stays `not_converged` until older rows decay past that pull, mirroring Student's t. When `ν` cannot be distinguished from `2`, `loc` and `scale` report while `nu_<t>` withholds as `shape_unidentified`.

#### Johnson's SU

Density and solver details for `family="johnsonsu"` (`scipy.stats.johnsonsu`), transforming a standard normal `u` through `sinh` with `z = (y − loc)/scale`:

```
u = γ + δ asinh(z) ~ N(0, 1),    f(y) = δ / (scale √(2π) √(1 + z²)) · exp(−u²/2)
```

`loc` and `scale` match scipy, `gamma_<t>` is skew `γ` (`0` symmetric, `> 0` longer left tail), and `delta_<t>` is tail parameter `δ ∈ [0.25, 100]` (approaching normal as `δ → ∞`). Skew and tail decouple cleanly, with closed-form quantiles `q_p = loc + scale sinh((Φ⁻¹(p) − γ)/δ)` and shortfalls.

Online Fisher scoring uses quadrature for expected information over `u`, initializing from `δ = 2`, `γ = 0`, and normal moments once `scale` reaches standard error `≤ 1/4`. Reporting requires half the weight since the last large move with gradient within sampling noise. Shape identification uses the one-sided Jarque-Bera test `n (S²/6 + max(K, 0)²/24)` (Jarque and Bera 1980) over weighted skewness `S`, excess kurtosis `K`, and Kish size `n`, requiring it to exceed `5.1384`. On normal data, the flat ridge toward `δ → ∞` causes slow drift marked `not_converged`, indicating `family="normal"` should be used.

#### The normal inverse Gaussian

Density and numerical integration details for `family="nig"` (`scipy.stats.norminvgauss`), a normal mean-variance mixture with inverse Gaussian mixing whose exponential tails sit between normal and Student's t. With `x = (y − loc)/scale`, `q = √(1 + x²)`, and `ζ = √(a² − b²)`:

```
f(y) = a K₁(a q) / (π scale q) · exp(ζ + b x)
```

`loc` and `scale` follow scipy, `a_<t>` governs tail weight (approaching normal as `a → ∞`), and `b_<t>` governs skew (`|b| < a`). Because CDF, quantiles, and shortfalls lack closed forms, `dist_fit` integrates the density via Gauss-Legendre quadrature in `asinh x` (where the integrand decays doubly exponentially) and solves quantiles by Newton's method on log-tail probability. When median-anchored integration would lose accuracy near `10⁻⁹` tails (`10⁻¹⁶` rounding), it switches to direct log-tail integration in a log-linearized variable, preserving accuracy down to `10⁻³⁰⁰` within `10⁻¹⁵` of 30-digit reference values. Any level failing solver tolerance emits null with `withheld_reason_<t>` set to `level_not_converged`. Online stepping and gating mirror Johnson's SU, reparameterized in the mean, log standard deviation, `asinh(b/ζ)`, and `ln ζ` to eliminate ridge drift between skew and location near normality.

### `dcc` — how do the correlations move from row to row?

*API:* [`rheon.spec.dcc`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc) — *Rust:* [`dcc.rs`](../../crates/rheon-core/src/dcc.rs) — *Outputs:* [fields](../OUTPUTS.md#dcc)

Dynamic conditional correlation (Engle 2002) and asymmetric DCC (Cappiello, Engle, and Sheppard 2006), tracking the full correlation matrix of `k` return series with two or three scalar parameters (fixed or learned row by row).

Use `dcc` on return series whose correlations evolve—or spike during joint sell-offs—for strictly out-of-sample pairwise correlation estimates (portfolio risk, hedge ratios, pair spreads). Each series is standardized by its own GARCH(1,1) margin, matching `garch`. Some series (such as a pegged rate or monthly series) lack conditional variance. If a margin buffer fills its cap without identifying a process, it falls back to a constant-variance margin standardized by the prior returns' root mean square. Its own variance reports null, while pairwise correlations still emit. If that margin later identifies a GARCH process, the correlation stage resets from that row so no fit mixes two standardization regimes. If a margin's retry fails to converge, the correlation pauses learning until the next retry. By default, margin warm-up doubles from `64` rows (reporting no variance), followed by correlation warm-up doubling from `max(64, next_power_of_two(2 k))` rows (reporting no correlation). Afterward, every row emits per-series variances, pairwise correlations, and the joint Gaussian log-density.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dcc), and output fields in [OUTPUTS.md](../OUTPUTS.md#dcc). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). Either `half_life` or `lam` is required (`"inf"` for no decay). Row weights scale likelihood contributions. Rows with weight `0` or any null target emit pre-row fields without learning.

#### The recursion

Let `z_t` be the row's standardized residuals (each return divided by the square root of its pre-row margin variance) and `n_t` their negative parts:

```
Q_{t+1} = (1 − α − β) Q̄ − γ N̄ + α z_t z_tᵀ + γ n_t n_tᵀ + β Q_t
R_t     = diag(Q_t)^{−1/2} Q_t diag(Q_t)^{−1/2}
Q̄ ← Q̄ + (w/W)(z zᵀ − Q̄),   N̄ ← N̄ + (w/W)(n nᵀ − N̄),   W ← λ W + w
```

`R_t` is the correlation matrix reported for row `t`, reverting toward the stream's weighted sample targets `Q̄` and `N̄`. Standard DCC(1,1) fixes `γ = 0`, while `asymmetric=True` enables `γ` to respond to joint negative shocks. With `margins="none"`, targets are treated as already standardized.

**Admissible parameter set.** Parameters stay within `α, β, γ ≥ 0` and `α + β + δ γ ≤ 1 − 10⁻⁴`, where `δ` is the largest eigenvalue of `Q̄^{−1/2} N̄ Q̄^{−1/2}`. This keeps the intercept `(1 − α − β) Q̄ − γ N̄` positive semi-definite, guaranteeing positive definite `Q_t` and valid correlation matrices `R_t`. Under finite fourth moments, it guarantees covariance stationarity because mean and variance recursions carry `β I` and `β² I` (a Student's t margin at `≤ 4` degrees of freedom triggers a one-time warning). Because `Q̄`, `N̄`, and `δ` evolve on every row, parameters pushed outside the set project back before computing the next `Q_t`. Fixed user-supplied parameters project fresh on each row so they recover automatically once targets move back.

#### The update

Each learned row of weight `w` steps parameters along the score of the second-stage quasi-log-likelihood `l_t = −½ (ln |R_t| + z_tᵀ R_t⁻¹ z_t)`, propagating `∂Q` recursively to obtain `∂R`:

```
r = w / W
H ← H + r (I_t − H)          I_t = ½ tr(R⁻¹ ∂R_i R⁻¹ ∂R_j)
θ ← Proj_H(θ + r H⁻¹ g_t)    g_t = ½ (uᵀ ∂R_i u − tr(R⁻¹ ∂R_i)),  u = R⁻¹ z
```

`Proj_H` projects onto the admissible set in `H`'s metric, mirroring `garch`. Without decay, `r = 1/(n + N)` after an `N`-row start. Under a finite half-life, `r` floors at `1 − λ` so targets and information forget at the same rate.

**Warm-up start.** After margins open, the first `warm_rows` rows (or `warm_span` clock span) buffer to compute weighted targets `Q̄` and `N̄`. Projected Fisher scoring fits `θ` from a small grid with `Q_1 = Q̄` to machine precision, then replays the buffer to initialize `H`.

**Identification gate.** A start opens only when its buffered sample identifies the correlation recursion:

1. **Well-conditioned target `Q̄`:** `Q̄` must be positive definite with condition number at most `1 / (k ε)`, rejecting constant or collinear series. When `alpha` and `beta` are fixed by the caller, this alone suffices to start.
2. **Sufficient evidence and LRT against constant correlation:** Learned starts require Kish count strictly above `k`, positive definite `H`, and a likelihood-ratio test against constant correlation. The null sets `α = β = 0` (plus `γ = 0` for ADCC). The test spends alpha `0.001 / (j (j + 1))` on try `j`, giving first-try χ² cuts of `15.2` (DCC, two restrictions) and `17.7` (ADCC, three).
3. **Convergence and localization:** The start must reach a projected Newton gain `≤ 10⁻⁶` nats (including boundary optima) and localize its parameters. Explicit `warm_rows`/`warm_span` starts check expected Fisher standard errors at Kish's count: `alpha`, `beta`, and ADCC `δ γ` each at most `1 / (2 √χ²₁(0.999)) ≈ 0.152`. They also require positive shock feedback `α + δ γ` and `SE(ln(1 − P)) ≤ 2`. Default starts (neither given) use conservative Bollerslev-Wooldridge sandwich errors `max(H⁻¹, H⁻¹ J H⁻¹)` (with score outer product `J`) so heavy-tailed streams wait as needed. Their cuts tighten to `max_se ≤ 1 / (4 √χ²₁(0.999)) ≈ 0.076`, `SE(ln(α + δ γ)) ≤ 1 / Φ⁻¹(0.95) ≈ 0.608`, and `SE(ln(1 − P)) ≤ 2`. Using plain cuts on default starts left online estimates `2×`–`7×` farther from full-sample fits, while explicit `warm_rows` keeps plain cuts so short half-lives can still open.

Failed starts retain their buffer and retry once the buffer doubles (up to `max_state_bytes`, then sliding the latest rows indefinitely without clearing). Withheld rows report `not_identified` when failing identification, `below_warm_rows` during warm-up or when short of the optimum, and `not_converged` while a margin's start has not reached its optimum. Under exponential decay, buffer evidence caps at Kish count `≈ (1 + λ)/(1 − λ)` (`289` at `half_life=100`). Choose a half-life several times larger than the sample needed to separate dynamic from constant correlation.

**State size and compute.** Steady state for `k` series takes `32 k² + 96` bytes for learned DCC and `48 k² + 144` for ADCC (`16 k² + 64` and `24 k² + 72` fixed). Each GARCH margin adds `168` bytes (`+17` for constant-variance fallback). Temporary warm-up buffers add `16` bytes per row per series for margins and `8 (k + 2)` bytes per row for correlation up to `max_state_bytes`. Each row takes `O(p k³)` work for `p` parameters (factoring/inverting `R` and forming `R⁻¹ ∂R`).

#### Rows and the clock

**Per-observation recursion.** Like `garch`, `Q_{t+1}` advances once per learned row regardless of elapsed clock gaps. Decay acts on the clock through targets `Q̄`/`N̄`, weight `W`, and step gain `r`, so a clock-based half-life forgets consistently across varying arrival rates. Warm-up accepts row counts (`warm_rows`, `margin_warm_rows`) or clock spans (`warm_span`, `margin_warm_span`, numeric or duration strings such as `"1d"`), warning past half of `max_state_bytes` and refusing at the cap.

**No hard window.** Although targets could run over a window, the online parameter sensitivities and information `H` depend on the full recursive path and cannot remove exiting rows. Use `half_life` to match memory across both targets and parameter tracking.

#### Example

**Recover true DCC(1,1) parameters online.** Simulate two standardized series with `(alpha, beta) = (0.04, 0.93)` over `20,000` rows and compare the learned fit to truth:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Configure true DCC(1,1) parameters and long-run correlation target.
rng = np.random.default_rng(3)
alpha, beta, qbar = 0.04, 0.93, np.array([[1.0, 0.5], [0.5, 1.0]])

# Simulate 20,000 standardized bivariate observations from the DCC recursion.
q, rows = qbar.copy(), []
for _ in range(20_000):
    d = np.sqrt(np.diag(q))
    z = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(2)
    q = (1 - alpha - beta) * qbar + alpha * np.outer(z, z) + beta * q
    rows.append(z)

# Persist the simulated series to Parquet.
z = np.array(rows)
pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}).write_parquet("z.parquet")

# Fit DCC online with no decay (already standardized inputs).
model = rp.spec.dcc("c", targets=["x", "y"], margins="none", half_life="inf")
bank = rp.ModelBank([model])
bank.fit(pl.scan_parquet("z.parquet"))

# Inspect fitted alpha and beta against ground truth.
coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
print(f"alpha: true 0.04, found {coef['alpha']:.2f}")
print(f"beta: true 0.93, found {coef['beta']:.2f}")
```

```text
alpha: true 0.04, found 0.04
beta: true 0.93, found 0.93
```

#### See also

Related correlation and volatility models:

- [`garch`](#garch--how-large-will-the-next-return-be): single-series conditional variance.
- [`deco`](#deco--one-correlation-for-the-whole-matrix): single average equicorrelation across many series in `O(k)` per row.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): fixed-decay pairwise correlations without fitting recursion parameters.

#### Notes

**First-order parity with offline two-stage MLE.** With gain `1/W` from an MLE start, `dcc` agrees to first order with Engle's offline second-stage estimator (sample-mean targets, scipy SLSQP, sandwich standard errors). Across `50` simulated `10,000`-row streams in six setups (`2` and `3` series, DCC and ADCC, normal and `t(5)`), all parameters fell within `2` standard errors (`≤ 1.17` normal, `≤ 1.95` `t(5)`). Median second-half correlation-path gap stayed at or below `0.017`. With GARCH margins against `arch`'s margins plus the same second stage, `10` streams across two forms stayed within `1.2` standard errors.

**Two-stage separation.** As in standard two-stage DCC, margin estimation error is not propagated into the correlation quasi-likelihood, and each margin uses `garch` unchanged.

### `realized` — how much did it move, and did it jump?

*API:* [`rheon.spec.realized`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized) — *Rust:* [`realized.rs`](../../crates/rheon-core/src/realized.rs) — *Outputs:* [fields](../OUTPUTS.md#realized)

One-pass realized volatility (realized variance, bipower variation, tripower variation) paired with Barndorff-Nielsen-Shephard and Lee-Mykland jump tests for each return series.

Use `realized` on sampled log returns to decompose total movement into continuous diffusion versus price jumps. Realized variance (`RV`) captures all moves, while bipower (`BV`) and tripower (`TV`) variation isolate the continuous component so `RV − BV` measures the jump contribution. The Barndorff-Nielsen-Shephard ratio test (`bns`) detects whether any jump occurred within the active span, while Lee and Mykland's statistic (`lm`) tests whether the current row's return itself is a jump against prior spot volatility. Each target runs independently. Combine `session` with `session_gap="reset"` to measure per-session totals, or use a window or half-life to track recent activity.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.realized), and output fields in [OUTPUTS.md](../OUTPUTS.md#realized). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused). Row weights scale return counts, while zero-weight rows do not advance clocks or enter products. Null returns are per target and bridge products across the skipped row to that target's previous present return. Gaps past `gap_cap` and session boundaries still decay sums as usual, but flush lag buffers (including Lee-Mykland's window) so no consecutive-return product spans across a gap or session boundary (`Σ_{j≥2}` within each session). Setting `session_gap="reset"` resets every sum at each new session.

#### The measures

For `n` returns `r_j`, let `a_j = |r_j|` and `μ_p = E|Z|^p` for standard normal `Z` (Barndorff-Nielsen and Shephard 2004, 2006, and Lee and Mykland 2008):

```text
RV  = Σ r_j²
BV  = μ_1^-2 Σ_{j≥2} a_j a_{j-1}                      μ_1^-2 = π/2
TV  = μ_{2/3}^-3 Σ_{j≥3} (a_j a_{j-1} a_{j-2})^(2/3)
TQ  = n μ_{4/3}^-3 Σ_{j≥3} (a_j a_{j-1} a_{j-2})^(4/3)
bns = √n (1 - BV/RV) / √(ϑ max(1, TQ/BV²))      ϑ = π²/4 + π - 5
lm  = r_i / σ_i,   σ_i² the mean of a_j a_{j-1} over the products before row i
```

`RV` estimates integrated variance plus squared jumps, whereas `BV` and `TV` isolate integrated variance alone. Under no jumps, `bns` is asymptotically standard normal, turning large and positive when jumps occur. Similarly, `√(2/π) · lm` approaches standard normal once `σ_i` averages enough prior products (following a Student's t with few degrees of freedom early on). Every output except `lm` and `lm_jump` uses strictly prior returns, so each row's return enters only its own jump test statistic and never the baseline volatility it is tested against.

**No small-sample factor.** Following the original papers, `realized` omits finite-sample multipliers such as `n/(n-1)` on `BV` or `n/(n-2)` on `TQ`. See [Tested against](#tested-against) below for exact conversion factors against libraries that include them.

**Window boundary counts.** A window of `W` returns contains `W - 1` adjacent pairs and `W - 2` adjacent triples, keeping every product inside the window only while all contributing returns remain inside.

**Effective count `n`.** `bns` and the jump flag use Kish's effective count `n = (Σ w)² / Σ w²` over active return weights (equal to the row count under unit weights and no decay). `TQ` scales instead by total weight `Σ w` so `TQ/BV² = 1` under constant volatility at any weights. Because `1 - BV/RV` has null variance `ϑ Σ w² / (Σ w)² = ϑ / n`, `bns` stays calibrated under exponential decay. Across `20,000` simulated null streams at `half_life=100`, its standard deviation stayed within `0.035` of `1` with `1%` rejection rate between `0.008` and `0.016`. Raw sums scale linearly with weights, whereas `n`, `bns`, and the jump flags are scale-invariant.

**Lee-Mykland jump flag.** Tests the maximum `|lm|` across `n` returns at family-wise significance `lm_alpha` (default `0.01`):

```text
C_n = √(2 ln n)/c - (ln π + ln ln n) / (2 c √(2 ln n))     S_n = 1 / (c √(2 ln n))
p_n = 2 Φ̄(c (C_n + S_n β*))       β* = -ln(-ln(1 - lm_alpha)),  c = √(2/π)
lm_jump = 2 P(t_ν > c |lm|) < p_n   ν = 2 m / (π²/4 + π - 3)
```

The asymptotic threshold `C_n + S_n β*` assumes known spot variance `σ_i²`, corresponding to per-row level `p_n` for normal `c · lm`. Here `σ_i²` averages `m` weighted adjacent products (Kish's count), each carrying relative variance `π²/4 + π - 3` (including adjacent-pair covariance). Satterthwaite's approximation therefore models `c · lm` as Student's t with `ν` degrees of freedom, converging to the asymptotic test as `m` grows. Without this finite-sample adjustment, jump-free `400`-return streams triggered false flags on `20%`–`25%` of runs (`260×` nominal size at `K = 10`). With the Student's t threshold, false-flag rates match the nominal `1%` level. Setting `lm_window_rows = K` computes `σ_i` exclusively from the target's `K - 1` preceding returns (the paper's local window). Omitting it reuses the active decay or window.

#### The forms

`realized` supports four memory modes:

- **One pass** (`half_life = inf`): cumulative measures over every return seen so far.
- **Exponential decay** (`half_life`): default mode, decaying each term by `0.5 ** (Δclock / half_life)`.
- **Row window** (`window_rows`): last `W` positive-weight rows, using `16 + 56 m` bytes per row for `m` targets (validated upfront against `max_state_bytes`, reporting the maximum fitting window on refusal).
- **Clock window** (`window_size`): rows within the trailing clock span (`closed` governs exact-boundary rows), monitored dynamically against `max_state_bytes` (warning once past half, refusing before exceeding).

Hard windows require `half_life = inf` because they forget by eviction rather than decay. Without a window, fixed state takes `8 + 160 m` bytes per group at any stream length.

#### Tested against

All measures and both jump tests are verified against R's `highfrequency` (`rRVar`, `rBPCov`, `rMPVar`, `rTPQuar`, `BNSjumpTest`, `intradayJumpTest`) and `yuima` (`bns.test`), with `RV` and `BV` verified against Python's `hfvol`. Tests span simulated paths (with and without planted jumps) alongside Binance BTCUSDT minute bars and ETCUSDT trades. Adjusting for `highfrequency`'s `N/(N-2)` tripower factor and `yuima`'s `n + 1` price-count convention, every measure matches within a few ulps and every test agrees to floating-point rounding. `intradayJumpTest` matches `√(2/π) · lm` under `dontIncludeLast = TRUE` (excluding the current return from its own spot variance, unlike its default).

#### See also

Related volatility and covariance models:

- [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise): block-level realized covariance robust to microstructure noise.
- [`garch`](#garch--how-large-will-the-next-return-be): parametric conditional variance fitted to return clustering.

### `power_variation` — power variation and kernel-weighted autocovariance

*API:* [`rheon.spec.power_variation`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation) — *Rust:* [`power_variation.rs`](../../crates/rheon-core/src/power_variation.rs) — *Outputs:* [fields](../OUTPUTS.md#power_variation)

One-pass multipower return variations and kernel-weighted autocovariances—the composable primitives underlying realized volatility and HAC variance estimators.

Use `power_variation` when you need custom multipower or kernel-weighted return sums, or want to combine several scales downstream in Polars. Each named entry in `terms` defines an output column:

- **Multipower terms** (`powers`): sums of products of powers of consecutive absolute returns (oldest first), such as `[2]` for realized variance, `[1, 1]` for bipower variation, or `[4/3, 4/3, 4/3]` for tripower quarticity. Setting `normalize` scales each sum by `W^(Σp/2 - 1) / Π μ_p` (Barndorff-Nielsen and Shephard's multipower variation), where `W` is the total return weight (`n` at unit weights with no decay).
- **Kernel terms** (`kernel`, `bandwidth`): `Σ_j [r_j² + 2 Σ_h c_h r_j r_{j-h}]` through lag `H` using Bartlett (Newey-West), Parzen, Tukey-Hanning, or rectangular weights `c_h = k(h/(H + 1))`. Setting `flat_top` assigns full weight to lag `1` via `c_h = k((h - 1)/H)` for flat-top realized kernels that cancel bid-ask bounce. Setting `center` centers returns about their mean, returning the weighted HAC long-run variance multiplied by `W`. Divide by `weight_sum_<t>` (`emit_target_weight=True`) instead of `n_kish`: under decay, `W = 1/(1 - λ)` whereas `n_kish = (1 + λ)/(1 - λ)` is roughly twice as large (both equal `n` at unit weights without decay).
- **Multi-scale subsampling** (`scale = K`): applies either term type to `K`-step overlapping returns averaged across all `K` offset grids (divided by `K`). Combining two scales yields two-scale realized variance `sub_K - (n̄_K / n̄_J) sub_J`, with `n̄_K = (n - K + 1) / K`. Here `n` is the unweighted return count without decay (or total weight `W` under weights or decay).

Every target emits `n_kish` (`(Σ w)² / Σ w²`, equal to row count at equal weights) beside its terms. No term includes small-sample adjustments like `n/(n - h)`. Apply any convention in Polars afterward. Memory modes match `realized`: cumulative (`half_life=inf`), exponential decay, row window (validated against `max_state_bytes` upfront), or clock window (validated live), retaining a term in a window only while all contributing returns remain inside. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.power_variation).

### `tdigest` — where do this column's quantiles stand?

*API:* [`rheon.spec.tdigest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest) — *Rust:* [`tdigest_model.rs`](../../crates/rheon-core/src/tdigest_model.rs) — *Outputs:* [fields](../OUTPUTS.md#tdigest)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a merging t-digest with uniform rank accuracy, evaluated strictly from prior rows.

Use `tdigest` for signed or zero-centered columns—returns, residuals, spreads—where relative-error sketches lose precision near zero. Each target maintains an independent digest per group. `tdigest` accumulates all history without forgetting. When you need expiring or decayed quantiles and tail means, use [`ddsketch`](#ddsketch--how-large-are-this-columns-quantiles-and-tails) with a half-life or hard window.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tdigest), and output fields in [OUTPUTS.md](../OUTPUTS.md#tdigest). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features`, `half_life`, and `lam` (all refused). `tdigest` refuses hard windows (merged centroids cannot subtract exiting rows) and exponential decay (min/max endpoints used for tail interpolation cannot decay). Row weights set centroid mass—uniform rescaling affects only `weight_sum`—and zero-weight or null rows emit pre-row fields without updating the digest.

#### The update

Each target `t` maintains a merging t-digest `D_t` (Dunning and Ertl 2019, scale function `k(q) = δ/(2π) asin(2q − 1)`), total weight `W_t`, and squared weight sum `S_t`. On a row of weight `w` and value `y`:

```text
q_p,t  = D_t.quantile(p)        read first: the rows before this one
es_p,t = the partial mass of the tail past q_p,t (below)
D_t    ← D_t + (y, w)           when w > 0 and y is present
W_t    ← W_t + w,   S_t ← S_t + w²
```

Centroids stay ordered by mean, spanning at most `1` unit in `k`-space, with an `8δ`-row incoming buffer. Before the first merge, queries read exact buffered rows. Afterward, reads merge a temporary copy (leaving state independent of read frequency) and interpolate between centroid centers from the observed minimum to maximum. Levels closer to `0` or `1` than `sin²(π/δ)/2` (`4.9e-4` at `δ = 100`) fall inside the outer half of an end centroid where interpolation collapses to a line toward the sample extreme. The constructor refuses such levels upfront and reports the required compression (`π / asin(√(2p))`, e.g., `223` for `0.0001`). Merge bounds `k⁻¹(k(q) + 1)` use series-evaluated `sin`/`cos` of `2π/δ` via sine addition for bit-identical centroids across platforms.

**Tail means from centroids.** Levels `< 0.5` report lower-tail expected shortfall `E[X | X ≤ q]`, while levels `≥ 0.5` (including the median) report upper-tail shortfall `E[X | X ≥ q]`. Accumulate tail mass `m = p W_t` from the lower end (or `m = (1 − p) W_t` from the upper end). Interior centroids enter at full mean, while the boundary centroid enters only for its remaining mass, clamped at `q_p,t` so `E[X | X ≤ q] ≤ q` (`max` for upper tails):

```text
es_p,t = (Σ_{i<j} m_i c_i + (m − M_{j−1}) min(c_j, q_p,t)) / m
```

Values retain their original sign (losses are not negated) and emit null whenever their quantile is withheld. Across `100,000`-row benchmark streams, centroid tail means stayed within `4.3%` of exact values at `δ = 100` and `1.2%` at `δ = 200`. Integrating the piecewise-linear CDF curve drifted up to `97%` on heavy tails because endpoint segments stretch to single extreme samples.

**Sample-size gating.** Using Kish's effective count `n_t = W_t²/S_t`, the `i`-th order statistic sits at expected rank `i/(n + 1)`. Levels past `1/(n + 1)` or `n/(n + 1)` extrapolate beyond sample extremes and emit null with `withheld_reason = "level_beyond_sample"`:

```text
p (n_t + 1) < 1   or   p (n_t + 1) > n_t
```

Under equal weights, `0.25`/`0.75` open at row `4`, `0.05`/`0.95` at row `20`, and `0.01`/`0.99` at row `100` without any hardcoded row floor.

**State size.** Each target stores up to `δ + 1` centroids and `8δ` buffered rows (`16` bytes each) plus a fixed header. That takes roughly `14.5 KB` per target at `δ = 100` and `29 KB` at `200`, fixed at any stream length. Specs exceeding `max_state_bytes` (`256 KB` default) are refused upfront.

#### Notes

**Rank accuracy against exact ranks and the `tdigest` package.** Benchmarks ran `20` seeds of `100,000` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) draws at levels `0.01`, `0.05`, `0.5`, `0.95`, and `0.99`. Maximum rank error `|F(q̂) − p|` was `2.0e-3` at `δ = 100` (bounded under `3.8e-3`) and `9.3e-4` at `δ = 200` (under `1.8e-3`), matching Python's `tdigest` package within the same tolerances. Error peaks at the median and tightens in the tails where `k_1` narrows centroids.

**Every read merges the buffer.** Each per-row query merges a copy of the buffer into the centroids in `O(δ log δ)` per target, making a `δ = 100` digest heavier per row than running moments.

### `ddsketch` — how large are this column's quantiles and tails?

*API:* [`rheon.spec.ddsketch`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch) — *Rust:* [`ddsketch_model.rs`](../../crates/rheon-core/src/ddsketch_model.rs) — *Outputs:* [fields](../OUTPUTS.md#ddsketch)

Streaming quantiles and tail means (value at risk and expected shortfall) per target from a relative-accuracy DDSketch supporting exact hard windows and exponential decay, evaluated strictly from prior rows.

Use `ddsketch` when you want guaranteed relative accuracy (such as within `1%` of the true quantile across orders of magnitude) for latencies, sizes, prices, or losses. Each target keeps its own sketch per group and can forget via exact hard windows (`window_rows` or `window_size`), rounded exponential decay (`half_life` or `lam`), or retain all history (`half_life=inf`). For zero-centered or signed values where rank error matters more than relative value error, use [`tdigest`](#tdigest--where-do-this-columns-quantiles-stand).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ddsketch), and output fields in [OUTPUTS.md](../OUTPUTS.md#ddsketch). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features` (refused) and `half_life`/`lam` beside a window (refused). Row weights set bucket mass—uniform rescaling changes only `weight_sum`—and zero-weight rows do not advance clocks or enter windows.

#### The update

Given `α = relative_accuracy` and `γ = (1 + α)/(1 − α)`, every positive value `x > 0` maps to bucket `k = ⌈log_γ x⌉` covering `(γ^(k−1), γ^k]`. Its representative `2γ^k/(1 + γ)` stays within relative error `α` of every value in the bucket (Masson, Rim, and Lee 2019, logarithmic mapping matching the `ddsketch` package). Negative values map by magnitude into a separate store, and values within ~`2.2e-308` of `0` enter a dedicated zero counter. For a row of weight `w` and value `y`:

```text
q_p,t  = the representative of the first bucket, in value order, whose weight reaches p W_t
es_p,t = (Σ_{k<j} c_k r_k + (m − C_{j−1}) r_j) / m
D_t    ← D_t + (y, w)           when w > 0 and y is present
W_t    ← W_t + w,   S_t ← S_t + w²
```

Levels `< 0.5` integrate the lower tail (`m = p W_t` from the smallest value), while levels `≥ 0.5` (including the median) integrate the upper tail (`m = (1 − p) W_t` from the largest). Truncating the boundary bucket to the exact remaining mass guarantees every quantile stays within relative error `α` of NumPy's `inverted_cdf`, and every tail mean stays within `α` times the tail's mean magnitude. Series-evaluated logarithms and powers keep bucket indices bit-identical across platforms.

**Exact hard windows.** A ring buffer stores each active row's weight and per-target bucket index. Exiting rows subtract their exact weight and drop emptied buckets. Whenever an exiting weight exceeds `2^20` times the remaining sum, bucket sums rebuild from the ring to prevent cancellation loss. Row windows too short to ever identify a requested level are refused upfront (`N ≥ 19` for `0.05`). Under clock windows, aged-out rows evict before the incoming row is read (`closed` governs rows at exact age `window_size`), and `weight_sum` reports only the active window's weight.

**Rounded exponential decay.** Under finite `half_life` or `lam`, each row multiplies every live bucket, the zero counter, and total weights by the clock-step factor `f` after reading and before adding itself, pruning buckets that underflow to `0`. A bucket created `k` rows earlier matches its exact rational decayed sum within relative error `2ku/(1 − 2ku)` (`u = 2⁻⁵³`, ~`2.2e-12` after `10,000` rows). Because decaying factors cannot be undone on single rows, use a hard window whenever exact row eviction is required. Platform math handles `f`, keeping decayed sketches consistent across platforms to the last bits.

**Sample-size gating.** Uses the same Kish-count rule as `tdigest`: any level with `p (n_t + 1) < 1` or `p (n_t + 1) > n_t` emits null with `withheld_reason = "level_beyond_sample"`.

**State size.** Only non-empty buckets are stored (`20` bytes per bucket, or `24` under a window to store row counts). Bucket count is bounded by the data's log-range divided by `ln γ` (roughly `1,470` per store spanning `1e-5` to `1e5` at default `α`), independent of stream length. Row windows add `window_rows (8 + 4m)` bytes for `m` targets (validated upfront). Bucket maps and clock-window rings are checked live against `max_state_bytes` (warning past half).

**Bounded collapse at `max_state_bytes`.** When live buckets hit the memory cap, the fullest sketch collapses the two smallest-magnitude buckets in its larger store (Masson, Rim, and Lee, Section 2.3), mapping future smaller values into that merged bucket. Total mass and ranks stay exact, so quantiles above the merged bucket preserve relative accuracy `α`, while quantiles or tails touching the merged bucket emit null with `withheld_reason = "level_collapsed"`. Under hard windows, exiting rows subtract from the merged bucket and restore uncollapsed accuracy once all merged rows leave. If a clock-window ring still exceeds the cap after full collapse, the run stops with an error.

#### Notes

**Parity against the `ddsketch` package and exact quantiles.** Benchmarks ran `20` seeds of `100,001` normal, lognormal, Student's `t(3)`, and Pareto(`2.5`) rows at unit and variable weights. Bucket keys and counts matched Python's `ddsketch` package exactly, representatives and quantiles agreed within `2` ulps, and every quantile and tail mean stayed within its theoretical `α` bound.

### `dependence` — nonlinear dependence: mutual information and rank correlations

*API:* [`rheon.spec.dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) — *Rust:* [`dependence.rs`](../../crates/rheon-core/src/dependence.rs) — *Outputs:* [fields](../OUTPUTS.md#dependence)

Online nonlinear dependence between every `(feature, target)` pair: plug-in binned mutual information (`"mi"`), Miller-Madow bias-corrected mutual information (`"mi_mm"`), Spearman's rho (`"spearman"`), Kendall's tau-b (`"kendall"`), and Chatterjee's xi (`"xi"`).

Use `dependence` when linear correlation misses curved, periodic, threshold, monotone-nonlinear, or heavy-tailed relationships. Every measure is emitted strictly **before** learning the current row—both in the per-row struct output and on demand as a Polars table via `ModelBank.dependence(spec, group=None)`. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) when you need linear correlations, slopes, t-statistics, lags, and binned target profiles across wide feature sets.

#### Measures and windows

`measures` selects any non-empty subset of five estimators (`"mi"` by default):

- **`"mi"`**: plug-in binned mutual information (in nats) over per-pair `bins × target_bins` contingency tables, supporting cumulative history (`half_life=inf`), exponential decay (`half_life` or `lam`), or exact hard windows (`window_rows` or `window_size`).
- **`"mi_mm"`**: Miller-Madow bias-corrected mutual information (in nats), subtracting `(B_xy − B_x − B_y + 1) / (2 N_e)` over non-empty joint cells and marginals. Kish's effective count `N_e = (Σw)²/Σw²` matches weighted proportion variance `Σw²/(Σw)²` (replacing unweighted `1/N`). That gives the exact first-order bias correction under arbitrary weights or decay (reducing to `N_e = N` unweighted).
- **`"spearman"`, `"kendall"`, `"xi"`**: exact rank measures over a hard row window (`window_rows`) or clock window (`window_size`, with `closed="right"` or `"both"`). Rank measures require a hard window and refuse finite decay. `"kendall"` maintains exact concordant, discordant, and tie counts incrementally on every enter/exit in `O(W)` per pair. `"spearman"` and `"xi"` refresh per-row outputs every `rank_every_rows` learned rows (default `1`) or `rank_every` clock units, while `ModelBank.dependence()` always evaluates fresh exact ranks on demand.

#### Bin edges and warm-up

For `"mi"` and `"mi_mm"`, supplying `bin_edges` and `target_bin_edges` upfront skips warm-up and enables output from row `1`. Otherwise, edges are learned once from an initial sample using `bin_rule="quantile"` (default) or `"fixed"` over `bin_warm_rows` positive-weight rows or `bin_warm_span` clock units. Default `bin_warm_rows` is `max(ceil(125 * max(B_x, B_y)² / 32), 5 * B_x * B_y)`. That bounds every 1D quantile edge's rank standard error (`sqrt(q (1 − q) / n)`, largest at the median) within a quarter bin and averages at least `5` rows per 2D cell. It shrinks to `window_rows` when smaller and respects `max_state_bytes`. During warm-up, MI outputs emit null with `withheld_reason = "below_warm_rows"`. Once warm-up finishes, buffered rows replay into the contingency tables (evicting down to any active window).

#### The update

For each `(x, y)` pair, let `n_ab` be joint cell `(a, b)`'s weight, `n_a` and `n_b` the marginals, and `N = sum n_ab`. Let `B_xy`, `B_x`, and `B_y` count strictly positive cells and marginals:

```text
MI    = sum_{n_ab > 0} (n_ab / N) * ln((n_ab / n_a) * (N / n_b))
MI_MM = MI - (B_xy - B_x - B_y + 1) / (2 * N_e)        N_e = (sum w)² / sum w²
tau_b = (n_c - n_d) / sqrt((n_0 - n_1) * (n_0 - n_2))
rho   = corr(avg_rank(x), avg_rank(y))
xi    = 1 - n * sum_{i=1}^{n-1} |r_{i+1} - r_i| / (2 * sum_{i=1}^n l_i * (n - l_i))
```

`MI` evaluates the ratio form via `libm::log` for cross-platform bit stability and floors at `0` against rounding noise. `"xi"` orders rows by `x` (breaking `x` ties deterministically oldest-first) using upper and lower `y` tie ranks `r_i` and `l_i`. Hard-window MI cells store integer row counts alongside float weights and rebuild from the ring whenever an eviction causes `w_out > 1e8 * remaining`, preserving exact zero cells and full precision after extreme weights.

#### State

Fixed-size components are checked upfront against `max_state_bytes` (default `256 KiB`, ceiling `64 MiB`):

- **MI tables**: `k * T * (B_x * B_y) * 8` bytes (`+4` bytes per cell for hard-window row counts), plus `W * (12 + 2*(k + T))` bytes for a row-window ring.
- **Rank windows**: `W * (16 + 8*(k + T))` bytes, plus `k * T * 48` bytes for incremental Kendall counters.
- **Example footprint** (`k = 10, T = 1, 16 × 16` bins, `W = 1,000`): ~`22 KiB` decayed MI, ~`53 KiB` hard-window MI, ~`105 KiB` ranks only, and ~`157 KiB` combined (under `256 KiB`).

With `window_size` or `bin_warm_span`, live bytes are checked atomically before each row enters, emitting a `ReadinessWarning` once past half of `max_state_bytes` and refusing the run before exceeding the cap.

#### Notes

**Parity against scikit-learn and scipy.** Across `50` bivariate Gaussian seeds (`rho = 0.8`, `8 × 8` fixed octile bins, `2,000` rows), `"mi"` matches `sklearn.metrics.mutual_info_score` within `1e-13` and decayed MI matches `scipy.stats.entropy` within `1e-12`. `"mi_mm"` matches exact Python Miller-Madow within `1e-13`, removing finite-sample bias relative to Gauss-Legendre binned population MI. Across `50` noisy parabola seeds (`W = 200`), `"spearman"`, `"kendall"`, and `"xi"` match `scipy.stats.spearmanr`, `scipy.stats.kendalltau(..., variant="b")`, and `scipy.stats.chatterjeexi` (on distinct `x`) within `1e-14`.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Linear models](linear.md) — regression, robust fits, splines, autoregression, kernel ridge, and trees.
- [Clustering and classification](clustering.md) — online clusters and supervised Gaussian or tree classifiers.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
