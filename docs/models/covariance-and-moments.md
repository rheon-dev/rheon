<!-- kind: reference -->
# Covariance, moments, and dependence

Nine models track running moments, covariance matrices, streaming principal components, nonlinear dependence, cycle power, and column data quality without fitting a regression target. `ew_cov`, `pca`, `ewm_moments`, `deco`, `spectral`, and `dependence` emit out-of-sample statistics on every row, while `marginal`, `rcov`, and `audit` accumulate tables read from bank state or closed groups. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`ew_cov`](#ew_cov--exponentially-weighted-moments) | accumulate | $O(k^2)$ state and per-row update | decays means and co-moments | sums pooled by block | running covariance, correlation, `mahal`, or exact PCA |
| [`pca`](#pca--streaming-principal-components) | step | $O(q k)$ state, $O(q^2 k)$ or $O(q k)$ | decays implicit covariance | refused | top principal components across wide columns |
| [`ewm_moments`](#ewm_moments--moments-to-any-order-lagged-or-not) | accumulate | $O(1)$ per named term (+ window blocks) | decays centered moments | exact row or clock window | skewness, kurtosis, cumulants, or lagged cross-moments |
| [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) | accumulate | $O(p T)$ pairs in state, $O(p T)$ step | decays pairwise moments & bins | sums pooled by block | screening hundreds or thousands of features against targets |
| [`deco`](#deco--one-correlation-for-the-whole-matrix) | accumulate | $O(m + K^2)$ state, $O(m)$ per row | decays standardizer & `rho` means | refused | one average equicorrelation across many series |
| [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise) | accumulate | $O(H k^2)$ lag sums per open block; $O(k^2)$ for a covariance at each row | refused (resets per closed block; `spot_bandwidth` decays the per-row covariance) | refused | noise-robust covariance from ticks or returns, per block or at each row |
| [`audit`](#audit--what-a-streams-columns-hold) | accumulate | $O(c D)$ counters (+ optional HLL++) | refused (whole-stream counts) | HLL++ sketch only (`distinct_window_size`) | profiling data quality and feeding `bank.check()` |
| [`spectral`](#spectral--how-strong-is-each-cycle) | accumulate | $O(P)$ complex sums per target | decays Fourier & Lomb-Scargle sums | sums by block, subtracted | tracking power at known cycle periods |
| [`dependence`](#dependence--nonlinear-dependence-mutual-information-and-rank-correlations) | accumulate | $O(k T B_x B_y)$ MI or $O(W(k + T))$ ranks | decays MI tables (refused for ranks) | exact row or clock window | mutual information, Spearman, Kendall, or Chatterjee's xi |

### `ew_cov` — exponentially weighted moments

*API:* [`rheon.spec.ew_cov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov) — *Rust:* [`ewcov.rs`](../../crates/rheon-core/src/ewcov.rs) — *Outputs:* [fields](../OUTPUTS.md#ew_cov)

Exponentially weighted moments, covariances, correlations, partial correlations, Mahalanobis distances, and principal components across feature columns.

| property | specification |
|---|---|
| **Use when** | You want per-row out-of-sample means, variances, full covariances, correlations, partial correlations, Mahalanobis distances, or exact PCA across a moderate column count; use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) for wide screening or [`pca`](#pca--streaming-principal-components) for wide PCA. |
| **Inputs & outputs** | `features` (no `targets`) → selected `stats` (`mean_<f>`, `var_<f>`, `std_<f>`, `cov_<a>_<b>`, `corr_<a>_<b>`, `partial_corr_<a>_<b>`, `mahal`, `loglik`, `pc<j>_*`, `lag_corr_*`). |
| **Cost & state** | $O(k^2)$ per-row Welford update (+ $O(k^3)$ when `mahal`, `partial_corr`, or scheduled `pca` runs); $O(k^2)$ state. |
| **Decay & window** | `half_life` decays running means and co-moments; supports snapshot-based `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals `k + 1` (minimum 2 for covariance); precision stats use fading `precision_prior`. |

Use `ew_cov` whenever you need per-row out-of-sample means, spreads, correlations, principal components, or Mahalanobis distances across a moderate number of columns. Each row takes one `O(k²)` step for `k` columns, whereas Polars expressions require `O(k²)` separate passes over the dataset for pairwise exponentially weighted correlations. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) to screen thousands of features against a few targets, [`deco`](#deco--one-correlation-for-the-whole-matrix) for a single matrix-wide equicorrelation, and [`rcov`](#rcov--a-blocks-realized-covariance-robust-to-noise) for noise-robust realized covariance per block.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ew_cov), and output fields in [OUTPUTS.md](../OUTPUTS.md#ew_cov). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`ew_cov` maintains the weighted mean `m`, centered second moment `C` (weighted mean of `(x − m)(x − m)ᵀ`), accumulated weight `W`, and sum of squared weights `Q`. It uses Welford's centered recursion because raw moments (`E[x xᵀ] − m mᵀ`) lose precision when column means sit far from zero. Factor `c` applies Bessel's correction using the Kish effective count `n = W² / Q`, matching Polars' `ewm_var` under its default (`bias=False`). Passing `bias=True` returns `C` directly (matching Polars' `bias=True` and `ddof=0`), while correlations stay unchanged because `c` cancels. Precision matrix `P` (evaluated pre-row) backs `partial_corr`, `mahal`, and `loglik`, with fading scale `s` on `precision_prior`. `raw_cov` reports uncentered second moments `C + m mᵀ` (divided by `W`, independent of `bias`), and both `raw_cov` and `loglik` accept one or more columns. Each lag `ℓ` in `lags` maintains `C_ℓ` using deviations from pre-row means:

```math
\begin{aligned}
W' &= \lambda W + w, & Q' &= \lambda^2 Q + w^2, & a &= \frac{\lambda W}{W'}, & b &= \frac{w}{W'}, & \delta &= x - m \quad (a + b = 1) \\
m' &= m + b \delta, & C'_{ij} &= a C_{ij} + a b\, \delta_i \delta_j, & c &= \frac{W^2}{W^2 - Q} && \bigl(1 \text{ under } \texttt{bias=True}\bigr) \\
\text{var}_i &= c\, C_{ii}, & \text{cov}_{ij} &= c\, C_{ij}, & \text{raw\_cov}_{ij} &= C_{ij} + m_i m_j, & \text{corr}_{ij} &= \frac{C_{ij}}{\sqrt{C_{ii} C_{jj}}} \\
\Sigma_{\text{reg}} &= c(C + s \cdot \text{precision\_prior} \cdot I), & P &= \Sigma_{\text{reg}}^{-1} && \bigl(s = 1 \text{ initially},\; s' = a s\bigr) \\
\text{partial\_corr}_{ij} &= -\frac{P_{ij}}{\sqrt{P_{ii} P_{jj}}}, & \text{mahal} &= \sqrt{\delta^\top P \delta}, & \text{loglik} &= -\tfrac{1}{2}\!\bigl(k \ln(2\pi) + \ln\lvert \Sigma_{\text{reg}} \rvert + \delta^\top P \delta\bigr) \\
C'_\ell &= a C_\ell + a b\,(x_t - m)(x_{t-\ell} - m)^\top && \text{(lag } 0 \text{ equals } C \text{ exactly)}
\end{aligned}
```

See *Bias* in the docstring's Notes for steady-state values of `c` at half-lives of `20` and `2` rows.

**Covariance shrinkage (`shrinkage`, `shrinkage_target`).** Setting `shrinkage` to `"ledoit_wolf"`, `"oas"`, or a fixed weight $s \in [0, 1]$ pulls $C$ toward target $T$ as $C_s = (1 - s) C + s T$ before precision, correlation, and PCA readouts (and adds `shrinkage` to `stats` when requested). Under the default `shrinkage_target="diagonal"` (Schäfer and Strimmer 2005, Target D), $T = \mathop{\mathrm{diag}}\nolimits(C)$ leaves variances intact and estimates $s$ strictly from off-diagonal entries of the correlation matrix $R$ of positive-variance features, excluding diagonal self-variance and trace terms. That makes `shrinkage`, `corr`, `partial_corr`, and `mahal` invariant to per-feature rescaling while scaling `cov` by $D \Sigma D$. At two or three strongly correlated features, shrinkage can still move sample correlations slightly farther from truth than no shrinkage. Pass `shrinkage_target="identity"` for eigenvalue shrinkage toward $\mu I$ ($\mu = \mathop{\mathrm{tr}}\nolimits(C) / p$, matching scikit-learn's `LedoitWolf`) when every feature shares one unit, or pass a custom symmetric PSD matrix with a fixed float `shrinkage`. `"ledoit_wolf"` is refused beside `window_size`.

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

- [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression): linear regression built on the same running co-moments.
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

| property | specification |
|---|---|
| **Use when** | Feature width $k$ is too large for an $O(k^2)$ covariance matrix and you need top $q$ principal components; use [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca` for exact dense eigenvectors or hard windows. |
| **Inputs & outputs** | `features` (no `targets`), `n_components` → `pc<j>_var`, `pc<j>_share`, `pc<j>_loading_<f>`, `pc<j>_score`. |
| **Cost & state** | $O(q^2 k)$ (`"svd"`) or $O(q k)$ (`"ccipca"`, `"oja"`) per row; $O(q k)$ state (linear in columns). |
| **Decay & window** | `half_life` decays implicit covariance trace and directions; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; writes each variance and share from its first rows, and withholds a component's loadings and score as `not_separated` until its gaps to its neighbors are past their sampling error. |

Use `pca` to track top directions, explained variances, and per-row projections when `k` is too large to maintain a `k x k` covariance matrix per group. State takes `8 (2 + 3k + qk + 2q)` bytes for `k` features and `q` tracked directions (plus one guard direction when budget allows). For `2,000` columns and `12` components, that is `256,224` bytes versus `16 MB` for `ew_cov`. For a few hundred columns or fewer, [`ew_cov`](#ew_cov--exponentially-weighted-moments)'s `pca` computes exact eigenvectors of the full covariance matrix and supports hard windows.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pca), and output fields in [OUTPUTS.md](../OUTPUTS.md#pca).

#### The update

All three algorithms track weight `W`, squared weight sum `Q`, mean `m`, and covariance trace `tr` without ever forming `C`. Letting `a = λW / W'`, `b = w / W'`, and `d = x - m`, the implicit covariance follows `C' = a C + a b d d'`:

- **`svd`** (default): decayed row-by-row incremental SVD (the streaming counterpart of scikit-learn's `IncrementalPCA`). The `q` directions scaled by `sqrt(a)` times their singular values are orthogonalized pairwise alongside `sqrt(a b) d`, retaining the `q` longest vectors. Exact whenever data rank is at most `q`.
- **`ccipca`**: candid covariance-free incremental PCA updating each variance-scaled eigenvector `v' = a v + a b (u . e) u` while deflating the residual vector across components in order.
- **`oja`**: Oja's stochastic rule updating `V` by `eta (V d) d'` with `eta = learning_rate b / tr'`, followed by sequential orthonormalization.

#### When a component is written

**A component's variance and share are written from its first rows**, once Kish's effective count `n` exceeds `j + 1`. A tie does not withhold them: the `j`-th largest eigenvalue is a continuous function of the covariance, tie or none. At a tie the two sample values are pushed apart, each by about one standard error.

**Its loadings and score wait until the component is told apart from both neighbors.** An eigenvector tied with a neighboring eigenvalue is unidentifiable, because any rotation within their subspace fits equally well. For variances `l >= m` with gap `g = l - m`, two conditions must hold at `9.21`, the 99th percentile of chi-squared with two degrees of freedom:

| condition | what it asks |
|---|---|
| `(n - 1) ln(((l + m)/2)^2 / (l m)) > 9.21` | the two eigenvalues differ, by Anderson's (1963) likelihood ratio, which assumes normal rows |
| `n g^2 / V > 9.21`, with `V = F_l + F_m - (2/3) sqrt(F_l F_m) - g^2` | the gap is past its own sampling error, read from `F_j`, the decayed mean of the rows' fourth powers along component `j` |

Under `"svd"`, `F_j` is carried through each turn of the directions by a rule that is exact for a change of order and approximate for a turn. On normal rows it stays within a few percent of the rows' own fourth powers. On `t(4)` rows it is usually within a factor of 2, and at times off by a factor of 5 or more.

The second condition is what makes the test safe on heavy tails. One row cannot pass it: a row that holds nearly all the variance has `n g^2 / V` near 1 whatever its size. With one factor of variance 6 over 49 equal ones, multivariate `t(5)` rows, and a half-life of 250, the second direction is a tie, and it was written on 0 of 60,000 rows (8 seeds). No fixed row floor is needed: early rows wait naturally while `n` is small, and a tie is withheld with `withheld_reason = "not_separated"` while both of its variances are eigenvalue estimates. Without decay, under `"svd"` with fewer components than columns, the last kept direction's variance is not one (see the third case below).

**Heavy tails cost waiting time.** On that stream the first direction, which is real, is written on 80% of rows and first at row 328 (median). With 200 columns it is written on under 1% of rows. Without decay, more rows open it. Under a decay only a longer half-life does, because `n` stops near `(1 + λ)/(1 - λ)`. The test reads the error of the variances' gap, which is wider than the direction's own error, so on heavy tails it also withholds sound directions. With two factors over 50 columns, `t(4)` rows, and a half-life of 60, the first direction is written on 59% of rows. Four in five of the withheld ones are within 20 degrees of the truth.

**A written direction is told apart, not exact.** With more columns than effective rows it can be far off and still written. One factor of variance 6 over 199 unit columns at a half-life of 60 is written on 94% of normal rows, 29 degrees from the truth.

**A single far row withholds the directions while it is remembered.** Its fourth power takes about twice as many half-lives to fade as its variance: 33 half-lives for a row 10,000 times the others at `half_life=250`. Without decay the directions can stay withheld for good. Clip such rows before they reach the model.

**Three cases are not caught.**

- **A far row whose own variance falls slowly past a component's**, as it does without decay and can at a half-life of 250. The two directions turn into each other over many rows, and the far row's can be written meanwhile. A row 100 times the others at row 1,000, with factors of variance 8 and 4, had its direction written in 11 of 12 seeds without decay, on 850 to 2,350 of the next 5,000 rows. At a half-life of 250 it was written in 7 of 12, on 66 to 543.
- **The component that took the far row's place** keeps that row's fourth moment after such a crossing, and can stay withheld long after the row has gone. In one of 8 undecayed `t(5)` streams, a first direction that ended 7 degrees from the truth was written on none of 7,500 rows.
- **A tie with the last kept direction, without decay**, under `"svd"` with fewer components than columns. That direction's variance reads low, so the tie can look like a gap. With variances 6, 3, 3 over 47 unit columns and two components, the tied direction was written on 9% of normal rows and 29% of `t(5)` rows; at a half-life of 250, on 0.6% and 1.7%.

Unlike `"svd"` and `"ccipca"`, `"oja"` tracks variances along moving vectors with effective rate `c/t` (`c = learning_rate / tr` per unit variance). Directions converge faster than sampling noise shrinks only when `c` times the gap to a neighbor exceeds `1/2`. Below that threshold, convergence lag mimics an eigenvalue gap. Across `20` features with variances `4, 4, 1, ...` at default gain (`4 · 3/26 = 0.46`), tied components leaked on `3` of `8` seeds. `"oja"` therefore additionally requires `learning_rate · gap / tr > 1/2` against each neighbor before it writes any of the component's fields, its variance included (otherwise emitting `"not_separated"`). High-dimensional streams with smaller gap-to-trace ratios require a larger `learning_rate`.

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

| property | specification |
|---|---|
| **Use when** | You want higher-order moments, skewness, kurtosis, cumulants, cross-moments, or lagged autocovariances emitted per row; use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for full pairwise correlation matrices. |
| **Inputs & outputs** | `terms` dict (no `targets`), `kind` → `<term>`, optional `se_<term>` (`emit_se=True`). |
| **Cost & state** | $O(1)$ Pébay centered recurrence per term (exact block merge on windows); bounded by requested terms, lags, and window. |
| **Decay & window** | `half_life` decays centered moments; supports exact `window_rows` and `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; individual terms stay null while denominator or lag pairs are undefined. |

Use `ewm_moments` to monitor higher-order distributional shape and serial dependence—skewness, kurtosis, cumulants, co-skewness across columns, or lagged autocovariances and autocorrelations—using named moment terms. Every field is computed strictly before learning the row so it can serve as an out-of-sample feature, in fixed state bounded by the requested terms, lags, and window. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for full mean, covariance, and correlation matrices across many columns, and use [`rp.ops.ewm_moments`](https://rheon-dev.github.io/rheon/ops.html#rheon.polars.ops.ewm_moments) ([WINDOWS.md](../WINDOWS.md)) to compute a single moment term as an inline Polars window column.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewm_moments), and output fields in [OUTPUTS.md](../OUTPUTS.md#ewm_moments). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each entry in `terms` maps an output name to column legs and integer powers. For example, `{"m3": {"x": 3}}` defines the third moment of `x`, `{"xy2": {"x": 1, "y": 2}}` a cross-moment, and `{"ac1": {"x": 1, "x@1": 1}}` the lag-1 autocovariance. Letting `ω_t` be row `t`'s cumulative decayed weight, `W = Σ ω_t`, and `z_t` the vector of legs:

```math
\begin{aligned}
\text{mean:} \quad m &= \frac{\sum \omega_t z_t}{W} \\
\text{central:} \quad \mu_a &= \frac{\sum \omega_t (z_t - m)^a}{W} && (a = \text{powers over legs}) \\
\text{raw:} \quad \mu'_a &= \frac{\sum \omega_t z_t^a}{W} \\
\text{standardized:} \quad s_a &= \frac{\mu_a}{\prod_j \mu_{2 e_j}^{a_j / 2}} && \text{(skewness, kurtosis, correlation)} \\
\text{cumulant:} \quad \kappa_p &= \mu_p - \sum_{j=2}^{p-2} \binom{p-1}{j-1} \kappa_j \mu_{p-j} && \text{(one leg)}
\end{aligned}
```

State holds `W`, means `m`, centered moments `c_a = μ_a` for all required sub-orders, and weight-power ratios `r_k = Σ ω_t^k / W^k` (`1 / r_2` is Kish's effective count). Each row merges via Pébay's centered recurrence:

```math
\begin{aligned}
W' &= \lambda W + w, & a &= \frac{\lambda W}{W'}, & b &= \frac{w}{W'}, & d &= z - m \\
c'_a &= \sum_{\beta \le a} \binom{a}{\beta} a\, c_{a-\beta} (-b d)^\beta + b (a d)^a && (c_0 = 1,\; c_1 = 0) \\
r'_k &= a^k r_k + b^k, & m' &= m + b d
\end{aligned}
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

| property | specification |
|---|---|
| **Use when** | You screen hundreds or thousands of features against a few targets in one pass (with optional lags or quantile bins); use [`dependence`](#dependence--nonlinear-dependence-mutual-information-and-rank-correlations) for mutual information and rank correlations. |
| **Inputs & outputs** | `targets`, `features` → per-row `weight_sum` only; full pairwise table via `bank.marginal()` or `bank.closed_groups()`. |
| **Cost & state** | $O(p T)$ per row ($O(p T)$ state + optional lags and `bin_budget` histogram cells); supports horizontal `shards`. |
| **Decay & window** | `half_life` decays pairwise moments and bins; supports snapshot `window_size` (refused with `feature_moments="shared"`). |
| **Warm-up & gates** | Default `min_weight=3`; optional `bins` learns edges over `bin_warm_rows` and refits `"huber"` bins at `bin_refit_rows`. |

Use `marginal` to screen hundreds or thousands of features against a few targets in one streaming pass. Each `(feature, target)` pair maintains a two-column [`ew_cov`](#ew_cov--exponentially-weighted-moments), taking `O(p·T)` per row for `p` features and `T` targets instead of `O((p + T)²)` for full joint covariance. Prefer `ew_cov` for joint covariance among a small set of columns, and [`ewridge`](regression.md#ewridge--exponentially-weighted-ridge-regression) or [`lasso`](regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs) for multivariate regression.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.marginal). Rows emit only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#marginal)), while [`bank.marginal()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.marginal) extracts the full pairwise table (see its docstring for every column definition). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

Five optional features extend the pairwise screen (the first two add columns to the table):

| setting | what it adds |
|---|---|
| `lags`, with `serial_rule` | lagged pair moments, serial-correlation-adjusted effective sample counts, and lead-lag correlations |
| `bins` | target moments binned across feature quantiles to capture nonlinear relationships missed by correlation |
| `window_size` | pairwise moments restricted to a hard window |
| `feature_moments="shared"` | one shared feature mean/variance across all targets, matching exact per-pair results whenever targets share non-null rows |
| `shards` | multi-threaded horizontal sharding of one wide spec with results the same to the bit at any thread count |

When a group closes, `bank.closed_groups()` writes pairwise summaries in `pair_*` list columns (such as `pair_split_gain`), using nested lists for per-pair vector metrics like `pair_lag_corr_xx` and `pair_bin_n` (`lag_corr_*` and `bin_*`).

#### The update

Each `(feature j, target t)` pair keeps its own `m_x`, `S_xx`, and `S_xy` over rows where `y_t` is present, alongside target-level `m_y` and `S_yy`. On each present-target row, with pre-row target weight `W_t` and squared weight sum `Q_t`:

```math
\begin{aligned}
W'_t &= \lambda W_t + w, & a &= \frac{\lambda W_t}{W'_t}, & b &= \frac{w}{W'_t}, & Q'_t &= \lambda^2 Q_t + w^2 \\
S'_{yy} &= a S_{yy} + a b (y_t - m_y)^2, & S'_{xx} &= a S_{xx} + a b (x_j - m_x)^2 \\
S'_{xy} &= a S_{xy} + a b (x_j - m_x)(y_t - m_y), & m' &= m + b(\text{value} - m) && \text{(for } m_y \text{ and each } m_x\text{)} \\
n_{\text{kish}} &= \frac{W_t^2}{Q_t}
\end{aligned}
```

Here `value` stands for `y_t` (stepping `m_y`) or `x_j` (stepping `m_x`), with every deviation measured against pre-row means. A null target decays `W_t` by `λ` and `Q_t` by `λ²` without changing moments, while any null feature skips the row.

At unit weights spaced by `Δclock`, `n_kish` approaches `(1 + λ)/(1 − λ)`. Under `bin_stat="huber"`, each bin maintains location `m` and Huber weight `Ω`. With threshold `c`, set by `bin_huber_delta` (default `1.345`) times pre-row target robust scale `σ_t`, and deviation `e = y − m`:

```math
\omega = w \cdot \min\!\left(1,\; \frac{c}{\lvert e \rvert}\right), \qquad \Omega' = \lambda \Omega + \omega, \qquad m' = m + \frac{\omega}{\Omega'}\, e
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
- [`huber`](regression.md#huber--robust-regression): Huber weighting mirrored by `bin_stat="huber"`.
- [`lasso`](regression.md#lasso--lasso-path-its-penalty-chosen-as-it-runs): joint sparse feature selection.

#### Notes

**Shared feature moments for multi-target speed (`feature_moments="shared"`).** When all targets are present on every row, sharing one mean and variance per feature across targets cuts memory below half while producing tables the same to the bit. At `20,000` pairs and ten targets, shared mode runs `2.7×` faster (measured 2026-09-29 over `4,000` rows, best of five runs of `crates/rheon-core/examples/marg_bench.rs`). When targets have missing entries, `var_x` and covariance centering reflect all rows—valid only under missingness independent of feature values. Shared mode supports `lags` and refuses `window_size`.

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

| property | specification |
|---|---|
| **Use when** | You summarize co-movement across many series with one average equicorrelation (or block equicorrelations) in $O(m)$ per row; use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for full pairwise correlations or [`dcc`](volatility-and-distributions.md#dcc--how-do-the-correlations-move-from-row-to-row) for GARCH-DCC matrices. |
| **Inputs & outputs** | `features` (no `targets`), optional `blocks` → `u`, `rho`, `loglik` (per block/pair when `blocks` is set). |
| **Cost & state** | $O(m)$ per row ($O(m + K^2)$ with $K$ blocks); $O(m + K^2)$ state. |
| **Decay & window** | `half_life` decays per-column standardizer and equicorrelation means; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=3`; withholds `below_warm_rows` until standardizer exceeds 5 effective rows. |

Use `deco` (Engle & Kelly) to track the average co-movement of many series in `O(m)` per row instead of `O(m²)`. It collapses the `m(m−1)/2` pairwise correlations of `m` series into one *equicorrelation* (`rho`), or one correlation per block and block pair when `blocks` is supplied. Use [`ew_cov`](#ew_cov--exponentially-weighted-moments) when you need individual pairwise correlations.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.deco), and output fields in [OUTPUTS.md](../OUTPUTS.md#deco). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each row is standardized against pre-row means and variances, `ζ_i = (x_i − m_i)/√v_i`, with sums `S₁ = Σ ζ_i` and `S₂ = Σ ζ_i²` taken over the `n` standardized features. The single-row estimate `u` follows Engle and Kelly's equation 20 (mean off-diagonal product divided by mean square), bounded in `[−1/(n − 1), 1]` (Lemma 2.3). Across two blocks `A` and `B`, the cross-block ratio is `u_AB`:

```math
\begin{aligned}
u &= \frac{A}{V}, & A &= \frac{S_1^2 - S_2}{n(n - 1)}, & V &= \frac{S_2}{n} \\
u_{AB} &= \frac{C}{\sqrt{V_A V_B}}, & C &= \frac{S_{1,A} S_{1,B}}{n_A n_B}
\end{aligned}
```

Because `u` is a single-row ratio, its expectation is biased toward `0`—reading `1/3` for a true `0.6` on two series and ~`0.41` for many series—regardless of matrix width or half-life. The reported correlation `rho` therefore averages numerator and denominator separately before dividing once, using weights `α` and `β` under `"linear"`:

```math
\begin{aligned}
W' &= \lambda W + w, & b &= \frac{w}{W'}, & \bar{A}' &= \bar{A} + b(A - \bar{A}), & \bar{V}' &= \bar{V} + b(V - \bar{V}) \\
\texttt{"ew":}\quad \rho &= \frac{\bar{A}}{\bar{V}} \\
\texttt{"linear":}\quad N' &= (1 - \alpha - \beta)\bar{A}' + \alpha A + \beta N, & D' &= (1 - \alpha - \beta)\bar{V}' + \alpha V + \beta D, & \rho &= \frac{N}{D}
\end{aligned}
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

**Reference parity.** The `"ew"` level matches scipy's weighted Gaussian MLE over the window, and `"linear"` matches averaging the full `n × n` DCC recursion (reducing to `"ew"` to the bit when `alpha` and `beta` equal `0`). `loglik` matches the exact dense Gaussian log-density of the implied equicorrelation matrix. See *Departures from the paper* in the docstring's Notes for the omitted alternative row estimate.

### `rcov` — a block's realized covariance, robust to noise

*API:* [`rheon.spec.rcov`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov) — *Rust:* [`rcov.rs`](../../crates/rheon-core/src/rcov.rs) — *Outputs:* [fields](../OUTPUTS.md#rcov)

Realized covariance of feature returns, robust to microstructure noise, per block or at each row.

| property | specification |
|---|---|
| **Use when** | You estimate noise-robust return covariance per discrete block (such as trading days) from noisy or asynchronous ticks; set `spot_bandwidth` for the covariance at each row, and use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for columns that are not returns. |
| **Inputs & outputs** | `features` → block `rcov` and `rcorr` in `bank.closed_groups()` under `group` and `group_close`; per-row `spot_cov_<a>_<b>` under `spot_bandwidth`; per-row `weight_sum` alone otherwise. |
| **Cost & state** | $O(H k^2)$ lag updates per row (kernel/pre-averaging evaluated on block close); $O(H k^2)$ per open block. `spot_bandwidth` takes $O(k^2)$ state and $O(k^2)$ per row, $O(k^3)$ where a matrix is checked or clipped under `"lag1"`. |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size` (closing a group resets block memory). `spot_bandwidth` is the memory of the per-row covariance. |
| **Warm-up & gates** | Default `min_weight=0`; reports each completed block when `group_close` triggers. A row's covariance is withheld as `not_identified` while a variance's standard error is as large as the variance. |

Use `rcov` to estimate return covariance over discrete blocks such as trading days when tick-level bid-ask bounce biases plain realized covariance. Use `kind="preavg"` for asynchronous or noisy observations. Set `spot_bandwidth` to follow the covariance from row to row ([A covariance at every row](#a-covariance-at-every-row)), and use [`ew_cov`](#ew_cov--exponentially-weighted-moments) for exponentially weighted moments of columns that are not returns.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rcov). Without `spot_bandwidth`, `rcov` requires `group` (identifying each block) and `group_close`, and its per-row output holds only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#rcov)). It refuses `half_life` and `lam` because closing a block resets memory. Each closed block's estimate appears in `bank.closed_groups()`. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each return vector `x` accumulates lag cross-products within its active block, and closing the block computes the estimator selected by `kind`. In `"kernel"`, `Gamma_h` sums lag-`h` cross-products up to bandwidth `H` using Parzen weights `k`.

**Automatic kernel bandwidth and 2-step IV pilot.** Under `kind="kernel"` with omitted `bandwidth`, `rcov` refuses `iv_stride <= noise_stride` upfront because the sparse integrated-variance grid must be coarser than the dense noise grid to separate signal from noise. By default (`iv_floor=None`), an initial bandwidth `H_0` starts from the small-sample-adjusted two-scale de-biased variance $`(\text{IV}_{\text{sparse}} - 2 n_{\text{sparse}} \omega^2) / (1 - n_{\text{sparse}} / n_{\text{dense}})`$, floored at $`\omega^2`$ ($`\xi \le 1`$). Two Parzen-kernel diagonal pilot passes on $`\Gamma`$ already in state ($`\text{IV}_1 = \mathop{\mathrm{diag}}\nolimits(K(H_0)) \to H_1`$ and $`\text{IV}_2 = \mathop{\mathrm{diag}}\nolimits(K(H_1)) \to H_2`$) then refine $`H`$ with zero extra state bytes. Passing an explicit `iv_floor` in `(0, 1]` replaces the pilot with a fractional floor (`iv_floor * RV_sparse`, or raw `iv_sparse` at `1.0`).

In `"preavg"`, returns are pre-averaged over `k_n` rows using tent weights `g` scaled by `theta` (default `1`), yielding `rcov_n` terms with finite-sample constants `psi1` and `psi2` (limiting to `1` and `1/12`). For a block of `n` returns and expected length `block_rows`:

```math
\begin{aligned}
\texttt{"plain":}\quad &\sum_j x_j x_j^\top \\
\texttt{"kernel":}\quad K &= \sum_{h=-H}^{H} k\!\left(\frac{h}{H + 1}\right) \Gamma_h, \qquad \Gamma_h = \sum_j x_j x_{j-h}^\top, \qquad \Gamma_{-h} = \Gamma_h^\top \\
H &= \left\lceil c^* \xi^{4/5} n^{3/5} \right\rceil, \qquad c^* = 3.5134 \quad \text{(unless } \texttt{bandwidth=} \text{ fixes it)} \\
\texttt{"preavg":}\quad \bar{Y}_i &= \sum_{j=1}^{k_n - 1} g\!\left(\frac{j}{k_n}\right) x_{i+j}, \qquad g(x) = \min(x,\, 1 - x) \\
\text{MRC} &= \frac{n}{\text{rcov}_n \cdot \psi_2 k_n} \sum_i \bar{Y}_i \bar{Y}_i^\top \\
\texttt{psd=True:}\quad &\text{MRC}, \qquad k_n = \lceil \theta \cdot \text{block\_rows}^{0.6} \rceil \\
\texttt{psd=False:}\quad &\frac{\text{MRC} - b \sum_j x_j x_j^\top}{1 - b}, \qquad k_n = \lfloor \theta \sqrt{\text{block\_rows}} \rfloor, \quad b = \frac{\psi_1}{2 \psi_2 k_n^2} \to \frac{6}{k_n^2}
\end{aligned}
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

#### A covariance at every row

**`spot_bandwidth=h` reports, at each row, the covariance per unit of clock just before it.** Each past return's products count `exp(-age / h)`, and their sum is divided by the clock those returns cover, so the estimate is the same on regular and irregular ticks:

```math
\begin{aligned}
\lambda &= e^{-d / h} \\
\texttt{"plain":}\quad S &\leftarrow \lambda S + x x^\top \\
\texttt{"lag1":}\quad S &\leftarrow \lambda S + x x^\top + \tfrac{1 + \lambda}{2} \left(x p^\top + p x^\top\right) \\
D &\leftarrow \lambda D + \mathit{dt}, \qquad \texttt{spot\_cov} = S / D \text{ before the row's own step}
\end{aligned}
```

Here `p` is the return before `x`, `dt` is the clock `x` covers, and `d` is the clock since the last learned row. `spot_kind="lag1"` adds the products of neighboring returns, which cancel the noise that a price error puts in both. It has two to three times the variance of `"plain"`, so choose `"plain"` where prices carry no noise. A `clock` column is optional: without one, a unit of clock is a row.

**You choose `h`, because the best value depends on how fast the covariance moves.** A long bandwidth averages more returns and lags further behind a change. The docstring's Notes give the value that balances the two, and what each row's estimate waits for.

**Follow a variance that jumps, under price noise.** The variance per second goes from `1` to `4` halfway, and the return correlation stays at `0.60`. Ten bandwidths after the start and after the jump, `"lag1"` reads both, and `"plain"` adds the price noise to each variance:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Two noisy prices, one tick a second. Volatility doubles at the halfway tick; the return correlation stays 0.6.
rng = np.random.default_rng(7)
n = 40_000
vol = np.where(np.arange(n) < n // 2, 1.0, 2.0)
z = rng.standard_normal((2, n))
latent = np.cumsum([vol * z[0], vol * (0.6 * z[0] + 0.8 * z[1])], axis=1)
observed = latent + rng.normal(0.0, 0.7, latent.shape)
pl.DataFrame({"sec": np.arange(n, dtype=float), "p1": observed[0], "p2": observed[1], "true_var": vol**2}).write_parquet("noisy_prices.parquet")

# A row is a return: difference the prices.
returns = pl.scan_parquet("noisy_prices.parquet").with_columns(pl.col("p1", "p2").diff())

# Read a covariance at every row, with each kind.
specs = [
    rp.spec.rcov(kind, features=["p1", "p2"], clock="sec", gap_cap=60.0,
                 spot_bandwidth=500.0, spot_kind=kind)
    for kind in ("plain", "lag1")
]
out = returns.rheon.fit_predict(specs).collect()

# Average each half, from ten bandwidths past the start and past the jump.
settled = out.filter(pl.col("sec") % (n // 2) > 5_000)
for kind in ("plain", "lag1"):
    s = settled.select("true_var", pl.col(kind).struct.unnest())
    s = s.with_columns(corr=pl.col("spot_cov_p1_p2") / (pl.col("spot_cov_p1_p1") * pl.col("spot_cov_p2_p2")).sqrt())
    v = s.group_by("true_var").agg(pl.col("spot_cov_p1_p1", "corr").mean()).sort("true_var")
    print(kind, [f"true {t:.0f}: variance {a:.2f}, correlation {c:.2f}" for t, a, c in v.iter_rows()])
```

```text
plain ['true 1: variance 1.95, correlation 0.30', 'true 4: variance 4.98, correlation 0.49']
lag1 ['true 1: variance 0.98, correlation 0.58', 'true 4: variance 4.04, correlation 0.59']
```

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

| property | specification |
|---|---|
| **Use when** | You profile stream hygiene (nulls, sentinels, frozen runs, tails, clock gaps, duplicate columns) standalone or alongside live models; pass the bank to `bank.check()`. |
| **Inputs & outputs** | `columns` (no `targets`/`features`) → per-row `weight_sum` (+ `approx_n_unique_<col>` under `distinct_precision`); tables via `bank.audit()` and `bank.check()`. |
| **Cost & state** | $O(c)$ per row ($O(c^2)$ with `pairs=True`); $O(c D)$ bounded counters (+ HLL++ sketch capped by `max_state_bytes`). |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size` (HLL++ sketch alone accepts `distinct_window_rows` or `distinct_window_size`). |
| **Warm-up & gates** | No prediction gates (`min_weight` refused); reads every row without skipping nulls or extremes. |

Use `audit` before modeling—or alongside live models in the same pass—to spot sentinel codes, frozen feeds, extreme tails, duplicate columns, and clock irregularities. Pass the fitted bank to [`bank.check()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.check) for automated diagnostics with actionable remedies, or call `bank.describe()` for compact stats on columns already fed to another model.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.audit). Without `distinct_precision`, per-row output holds only `weight_sum` ([OUTPUTS.md](../OUTPUTS.md#audit)) and [`bank.audit()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.audit) returns the full column table (see its docstring for every column). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

**Approximate distinct counts (`distinct_precision`).** Setting `distinct_precision` (`8` to `16`) enables a HyperLogLog++ sketch per column (SplitMix64 hashing with HLL++ linear-counting thresholds and empirical bias tables), adding `approx_n_unique` beside `n_unique` in `bank.audit()` and per-row out-of-sample `approx_n_unique_<col>` fields in `fit_predict`. Optional `distinct_window_rows` or `distinct_window_size` (`closed="right"` or `"both"`) restricts only the HLL++ sketch to a sliding window via per-register Pareto frontiers of `(rank, stamp)` pairs, while all other audit counts remain whole-stream. Clock windows read raw clock stamps (gaps exceeding `gap_cap` empty a shorter window, and pooled groups share one clock). `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`) caps sketch overhead when omitted and total group state when set, validated upfront and dynamically on sliding windows. Each sliding HLL++ column uses `8 · 2^p` bytes plus heap overhead (`1,024` bytes on rows, `3,072` on clocks) and `48` bytes (rows) or `120` (clocks) per undominated value. That frontier averages `0.74` entries per register at `m` distinct values and rises by `0.5` per doubling, reaching the default cap near `1,500` distinct values on one clock column at `p = 12`.

#### The update

Each incoming value `x` is classified first: nulls, NaNs, `+inf`, `-inf`, and finite magnitudes above `1e100` increment separate counters, and all remaining values are usable. Usable values step central moment sums `M2`, `M3`, and `M4` via Terriberry's recursion (`n` prior usable values) and increment exact value counters (switching to a Misra-Gries summary past `distinct_cap` distinct values). Nothing decays. Zero-weight rows never enter counts, moments, counters, pairs, or clock steps. Because `audit` takes no `weight` column, every row weighs `1`:

```math
\begin{aligned}
n' &= n + 1, & d &= x - \text{mean}, & e &= \frac{d}{n'}, & t &= d \cdot e \cdot n \\
\text{mean}' &= \text{mean} + e \\
M'_4 &= M_4 + t e^2 (n'^2 - 3 n' + 3) + 6 e^2 M_2 - 4 e M_3 \\
M'_3 &= M_3 + t e (n' - 2) - 3 e M_2 \\
M'_2 &= M_2 + t
\end{aligned}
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

| property | specification |
|---|---|
| **Use when** | You monitor cycle power at known periods online via exponentially weighted Fourier or irregular-clock Lomb-Scargle periodograms; use [`ar`](forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past) to forecast from lags. |
| **Inputs & outputs** | `targets`, `periods` (refuses `features`) → `power_p<k>_<t>`. |
| **Cost & state** | $O(P)$ complex updates per target for $P$ periods; $O(P)$ state (+ snapshot blocks under `window_size`). |
| **Decay & window** | `half_life` decays complex Fourier/Lomb-Scargle sums; supports snapshot-based `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; gaps past `gap_cap` or session breaks reset phase; Lomb-Scargle waits until phases separate sine and cosine. |

Use `spectral` to monitor known periodicities online—such as daily load cycles, weekly sales rhythms, or vibration harmonics. Every row reports pre-row spectral power at each target period under the spec's `half_life`. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.spectral), and output fields in [OUTPUTS.md](../OUTPUTS.md#spectral). `spectral` takes no `features`.

#### The update

For each frequency `f` (inverse period), clock step `Δ`, weight `w`, and target `x`, let `r = e^{2πi f Δ}` rotate the complex transform:

```math
\begin{aligned}
X &\leftarrow \lambda r X + w x, & U &\leftarrow \lambda r U + w \\
A &\leftarrow \lambda A + w, & B &\leftarrow \lambda B + w x, & Q &\leftarrow \lambda^2 Q + w^2 \\
P &= \frac{c\,\lvert X - m U \rvert^2 \cdot \text{spacing}}{Q} && \left(\text{density; } m = \frac{B}{A}\right)
\end{aligned}
```

Here `X` tracks the exponentially weighted Fourier sum at amplitudes `w·λ^age` referenced to the current clock, and `U` subtracts the weighted mean `m`. Factor `c` equals `1` at zero frequency and Nyquist, and `2` elsewhere. Setting `scaling="spectrum"` emits `c·|X − m·U|² / A²`. Trigonometric evaluations use a deterministic pure-Rust math implementation so states stay the same to the bit across platforms. Any session change or gap exceeding `gap_cap` clears the transform because phase continuity breaks across the gap.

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

- [`ar`](forecasting-and-trees.md#ar--an-autoregression-on-the-targets-own-past): predict a series from its own autoregressive lags.
- [`ew_cov`](#ew_cov--exponentially-weighted-moments): running variance without decomposing into cycle periods.

#### Notes

**Reference parity.** On evenly spaced clocks (spacing `0.5`), pre-row power matches scipy's `periodogram(x − m, fs=2, window=a, detrend=False)` (with decay amplitudes `a`) to `1e-9` across arbitrary frequencies, Nyquist, both scalings, and with or without decay. On weighted irregular clocks, it matches the direct NumPy definition to `1e-9`.

### `dependence` — nonlinear dependence: mutual information and rank correlations

*API:* [`rheon.spec.dependence`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.dependence) — *Rust:* [`dependence.rs`](../../crates/rheon-core/src/dependence.rs) — *Outputs:* [fields](../OUTPUTS.md#dependence)

Online nonlinear dependence between every `(feature, target)` pair: plug-in binned mutual information (`"mi"`), Miller-Madow bias-corrected mutual information (`"mi_mm"`), Spearman's rho (`"spearman"`), Kendall's tau-b (`"kendall"`), and Chatterjee's xi (`"xi"`).

| property | specification |
|---|---|
| **Use when** | Linear correlation misses curved, periodic, threshold, or monotone-nonlinear relationships between features and targets; use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) for fast linear screening. |
| **Inputs & outputs** | `targets`, `features`, `measures` → `mi_<f>_<t>`, `mi_mm_<f>_<t>`, `spearman_<f>_<t>`, `kendall_<f>_<t>`, `xi_<f>_<t>`, plus `bank.dependence()`. |
| **Cost & state** | $O(k T)$ MI bin update or $O(W k T)$ rank update; $O(k T B_x B_y)$ MI tables or $O(W(k + T))$ window ring within `max_state_bytes`. |
| **Decay & window** | `half_life` decays MI tables (refused for rank measures); supports exact `window_rows` and `window_size` (required for ranks). |
| **Warm-up & gates** | Default `min_weight=0`; MI withholds `below_warm_rows` while learning bin edges unless `bin_edges` are supplied. |

Use `dependence` when linear correlation misses curved, periodic, threshold, monotone-nonlinear, or heavy-tailed relationships. Every measure is emitted strictly **before** learning the current row—both in the per-row output column and on demand as a Polars table via `ModelBank.dependence(spec, group=None)`. Use [`marginal`](#marginal--every-pairs-moments-kept-in-the-state) when you need linear correlations, slopes, t-statistics, lags, and binned target profiles across wide feature sets.

#### Measures and windows

`measures` selects any non-empty subset of five estimators (`["mi_mm"]` by default):

- **`"mi_mm"`**: Miller-Madow bias-corrected mutual information (in nats), subtracting `(B_xy − B_x − B_y + 1) / (2 N_e)` over non-empty joint cells and marginals. Kish's effective count `N_e = (Σw)²/Σw²` matches weighted proportion variance `Σw²/(Σw)²` (replacing unweighted `1/N`). That gives the exact first-order bias correction under arbitrary weights or decay (reducing to `N_e = N` unweighted). Negative readings are left unclamped and mean no dependence was found: under independence an unbiased estimator reads below `0` about half the time, and clamping at `0` reintroduces upward bias.
- **`"mi"`**: uncorrected plug-in binned mutual information (in nats) over per-pair `bins × target_bins` contingency tables, supporting cumulative history (`half_life=inf`), exponential decay (`half_life` or `lam`), or exact hard windows (`window_rows` or `window_size`).
- **`"spearman"`, `"kendall"`, `"xi"`**: exact rank measures over a hard row window (`window_rows`) or clock window (`window_size`, with `closed="right"` or `"both"`). Rank measures require a hard window and refuse finite decay. `"kendall"` maintains exact concordant, discordant, and tie counts incrementally on every enter/exit in `O(W)` per pair. `"spearman"` and `"xi"` refresh per-row outputs every `rank_every_rows` learned rows (default `1`) or `rank_every` clock units, while `ModelBank.dependence()` always evaluates fresh exact ranks on demand.

#### Bin edges and warm-up

For `"mi"` and `"mi_mm"`, supplying `bin_edges` and `target_bin_edges` upfront skips warm-up and enables output from row `1`. Otherwise, edges are learned once from an initial sample using `bin_rule="quantile"` (default) or `"fixed"` over `bin_warm_rows` positive-weight rows or `bin_warm_span` clock units. Default `bin_warm_rows` is `max(ceil(125 * max(B_x, B_y)² / 32), 5 * B_x * B_y)`. That bounds every 1D quantile edge's rank standard error (`sqrt(q (1 − q) / n)`, largest at the median) within a quarter bin and averages at least `5` rows per 2D cell. It shrinks to `window_rows` when smaller and respects `max_state_bytes`. During warm-up, MI outputs emit null with `withheld_reason = "below_warm_rows"`. Once warm-up finishes, buffered rows replay into the contingency tables (evicting down to any active window).

#### The update

For each `(x, y)` pair, let `n_ab` be joint cell `(a, b)`'s weight, `n_a` and `n_b` the marginals, and `N = sum n_ab`. Let `B_xy`, `B_x`, and `B_y` count strictly positive cells and marginals:

```math
\begin{aligned}
\text{MI} &= \sum_{n_{ab} > 0} \frac{n_{ab}}{N} \ln\!\left(\frac{n_{ab}}{n_a} \cdot \frac{N}{n_b}\right) \\
\text{MI}_{\text{MM}} &= \text{MI} - \frac{B_{xy} - B_x - B_y + 1}{2 N_e}, \qquad N_e = \frac{(\sum w)^2}{\sum w^2} \\
\tau_b &= \frac{n_c - n_d}{\sqrt{(n_0 - n_1)(n_0 - n_2)}} \\
\rho &= \mathop{\mathrm{corr}}\nolimits\!\bigl(\mathop{\mathrm{avg\_rank}}\nolimits(x),\; \mathop{\mathrm{avg\_rank}}\nolimits(y)\bigr) \\
\xi &= 1 - \frac{n \sum_{i=1}^{n-1} \lvert r_{i+1} - r_i \rvert}{2 \sum_{i=1}^n l_i (n - l_i)}
\end{aligned}
```

`MI` evaluates the ratio form via `libm::log` for cross-platform bit stability and floors at `0` against rounding noise; `MI_MM` leaves negative values unclamped so independent columns stay centered at `0`. `"xi"` orders rows by `x` and averages ties in `x` analytically over all uniformly random tie breaks (matching the expectation of `scipy.stats.chatterjeexi`), using upper and lower `y` tie ranks `r_i` and `l_i`. Hard-window MI cells store integer row counts alongside float weights and rebuild from the ring whenever an eviction causes `w_out > 1e8 * remaining`, preserving exact zero cells and full precision after extreme weights.

#### State

Fixed-size components are checked upfront against `max_state_bytes` (default `256 KiB`, at most `max_total_bytes`):

- **MI tables**: `k * T * (B_x * B_y) * 8` bytes (`+4` bytes per cell for hard-window row counts), plus `W * (12 + 2*(k + T))` bytes for a row-window ring.
- **Rank windows**: `W * (16 + 8*(k + T))` bytes, plus `k * T * 48` bytes for incremental Kendall counters.
- **Example footprint** (`k = 10, T = 1, 16 × 16` bins, `W = 1,000`): ~`22 KiB` decayed MI, ~`53 KiB` hard-window MI, ~`105 KiB` ranks only, and ~`157 KiB` combined (under `256 KiB`).

With `window_size` or `bin_warm_span`, live bytes are checked atomically before each row enters, emitting a `ReadinessWarning` once past half of `max_state_bytes` and refusing the run before exceeding the cap.

#### Notes

**Parity against scikit-learn and scipy.** Across `50` bivariate Gaussian seeds (`rho = 0.8`, `8 × 8` fixed octile bins, `2,000` rows), `"mi"` matches `sklearn.metrics.mutual_info_score` within `1e-13` and decayed MI matches `scipy.stats.entropy` within `1e-12`. `"mi_mm"` matches exact Python Miller-Madow within `1e-13`, removing finite-sample bias relative to Gauss-Legendre binned population MI. Across `50` noisy parabola seeds (`W = 200`), `"spearman"`, `"kendall"`, and `"xi"` match `scipy.stats.spearmanr`, `scipy.stats.kendalltau(..., variant="b")`, and `scipy.stats.chatterjeexi` (on distinct `x`) within `1e-14`.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
