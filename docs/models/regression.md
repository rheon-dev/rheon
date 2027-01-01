<!-- kind: reference -->
# Regression models

Fourteen models regress one or more numeric targets on feature columns, spanning closed-form least squares, state-space filtering, robust and asymmetric losses, linear-time gradient updates, generalized linear models, censored regression, and monotone calibration. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) | solve | $O(k^2)$ state, $O(k^2)$ update + scheduled $O(k^3)$ solve | decays running sums | snapshot subtraction | default regression or ridge/feature-set grids |
| [`rls`](#rls--recursive-least-squares) | solve | $O(k^2)$ factor, $O(k^2)$ per row | decays sums `A` and `b` | refused | exact every-row solve or ill-conditioned features |
| [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) | solve | $O(k^2)$ Gram + path, scheduled CD | decays sums and selection error | snapshot subtraction | sparse online L1/elastic-net path selection |
| [`kalman`](#kalman--random-walk-β-dynamic-linear-model) | filter | $O(k^2)$ covariance, $O(k^2)$ per row | noise & scaler (`coef_half_life` drifts slopes) | refused | coefficients drift as random walks or need smoothing |
| [`huber`](#huber--robust-regression) | reweight | $O(k^2)$ per target, scheduled solve | decays weighted sums & MAD scale | refused | heavy target outliers pull least squares off |
| [`quantile`](#quantile--robust-regression) | reweight | $O(k^2)$ per target, scheduled solve | decays weighted sums & MAD scale | refused | conditional median or tail percentiles (`tau`) |
| [`expectile`](#expectile--expectile-regression) | reweight | $O(k^2)$ per target, $O(k^3)$ solve | decays asymmetric running sums | exact row or clock window | tail levels sensitive to outlier magnitude |
| [`sgd`](#sgd--stochastic-gradient-descent) | step | $O(k)$ state and per-row step | decays scaler, loss scales & AdaGrad | refused | wide features needing $O(k)$ steps across six losses |
| [`pa`](#pa--passive-aggressive-regression) | step | $O(k)$ state and per-row step | decays scaler & margin spread | refused | $O(k)$ margin steps with no learning rate to tune |
| [`ftrl`](#ftrl--online-logistic-regression) | step | $O(k)$ state and per-row step | decays per-coordinate sums | refused | sparse $0/1$ logistic or wide L1 linear streams |
| [`fm`](#fm--factorization-machines) | step | $`O(k\,n_f)`$ state and per-row step | decays AdaGrad's sums | refused | products of features, as a user by an item, too many to fit one weight each |
| [`glm`](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) | step | $O(k^2)$ Gram, $O(k^3)$ Newton step | decays weighted Gram `G` | refused | counts, positive amounts, proportions, Tweedie totals, overdispersed counts, or exposures |
| [`tobit`](#tobit--censored-regression) | step | $O(k^2)$ information, $O(k^3)$ Newton step | decays the information `G` | refused | a target that piles up at a limit: censored below, above, or both; or known only to lie in a band (interval regression) |
| [`isotonic`](#isotonic--a-monotone-function-of-one-feature) | solve | $O(m)$ knots, local PAV repair | clock-origin row weights | exact row or clock window | monotone calibration of one feature |

The chart compares how `ewridge`, `kalman`, and `huber` track a drifting slope across an outlier burst and an abrupt regime jump:

![Online slope tracking comparison across ewridge, kalman, and huber](../assets/drift-tracking-comparison.svg)

Several parameters are shared across regression models:

| parameters | taken by | explained under |
|---|---|---|
| `ridge`, `ridge_factor` | `ewridge` (`ridge` scalar or list grid); `huber`, `quantile`, `expectile`, and `glm` (scalar). Omitted `ridge` on unstandardized mean-scale `ewridge`, `huber`, and `quantile` defaults to variance-relative `ridge_factor * c_ii` (`1e-6 * c_ii`). `rls` refuses `ridge` and takes `delta` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `solve_every`, `max_rows_between_solves` | `ewridge`, `lasso`, `huber`, `quantile`; `expectile` and `glm`, which solve on every row by default (`glm` refuses a schedule under `"inverse"`, `"power"`, `"identity"`, and `"sqrt"` links) | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) |
| `target_gaps` | `ewridge`, `lasso` | [`ewridge`'s docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) |
| `window_size` | `ewridge`, `lasso`, `expectile`, `isotonic` | [A hard window](../MODELS.md#a-hard-window) and [Forget rows past a window](../how-to/forget-rows-past-a-window.md) |
| `standardize` | `ewridge`, `huber`, and `quantile` (off by default); `kalman`, `sgd`, `pa`, `ftrl`, `expectile`, and `glm` (on by default). `lasso` always standardizes. With explicit `ridge`, `True` measures each slope's penalty in its feature's spread about its mean and `False` in raw units (omitted `ridge` on unstandardized mean-scale `ewridge`, `huber`, and `quantile` uses `ridge_factor * c_ii`). `glm` also takes `None`, which scales by each feature's mean square about 0. `rls` refuses `standardize`, since its prior (`delta`, `coef_prior`) is in the features' own units | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression), [`kalman`](#kalman--random-walk-β-dynamic-linear-model), and [`ftrl`](#ftrl--online-logistic-regression) |
| `coef_min`, `coef_max`, `coef_sum` | `ewridge` (and `rheon.gram.solve`), `sgd`, `pa` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`sgd`](#sgd--stochastic-gradient-descent) |
| `constraints` | `ewridge`, `rls` (and `rheon.gram.solve`) | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `weight` | every model (`rls`, `kalman`, `sgd`, `pa`, `ftrl`, and `glm` scale sums or steps rather than weighted means) | [Weights](../how-to/weight-rows.md) |

### `ewridge` — exponentially weighted ridge regression

*API:* [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) — *Rust:* [`ewridge.rs`](../../crates/rheon-core/src/ewridge.rs) — *Outputs:* [fields](../OUTPUTS.md#ewridge)

Exponentially weighted ridge regression solved from running sums.

| property | specification |
|---|---|
| **Use when** | Default starting regression for numeric targets, or when solving `ridge` and `feature_sets` grids from one shared Gram; switch to [`huber`](#huber--robust-regression) for target outliers or [`kalman`](#kalman--random-walk-β-dynamic-linear-model) for drifting slopes. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`, `support_coef`, optional `pred_std_<t>` (`evidence=True`). |
| **Cost & state** | $O(k^2)$ per-row Gram update + scheduled $O(k^3)$ Cholesky solve; $O(k^2)$ state per half-life instance. |
| **Decay & window** | `half_life` decays running sums; supports snapshot-based `window_size` (`snapshot_every`, `window_budget`). |
| **Warm-up & gates** | Default `min_weight=0` with `max_error_inflation=sqrt(2)` active. At `ridge=0`, duplicated or collinear features are fitted with the smallest coefficients in standard-deviation units and counted in `solve_failures`; `ill_conditioned` withholds nearly dependent ones, where the running sums show the fit to be over a tenth of a standard error from least squares, and a system that a thousandth of each column's variance does not settle. |

Start with `ewridge` for any numeric target. Because it keeps a [Gram](../GLOSSARY.md#fitting-a-model) (running sums of feature means and co-moments), a single spec fits grids of `ridge` penalties and `feature_sets` with only one extra solve per grid point. Switch to another linear model when the data require extra structure: [`kalman`](#kalman--random-walk-β-dynamic-linear-model) for drifting coefficients, [`huber`](#huber--robust-regression) for heavy outliers, [`quantile`](#quantile--robust-regression) for conditional quantiles, or [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for sparse coefficients. When per-row learning must stay `O(k)` for `k` features instead of `O(k²)`, use [`sgd`](#sgd--stochastic-gradient-descent) or [`pa`](#pa--passive-aggressive-regression).

Keyword arguments, defaults, and refusals are documented in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge), and emitted fields in [OUTPUTS.md](../OUTPUTS.md#ewridge). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Under the default `target_gaps="own_rows"`, `S_j`, `η_j`, and their weight `W_j` accumulate strictly over rows where `y_j` is non-null. Under `"pairwise"`, a single `S` weighted by `W` accumulates over every row, while `η_j`, `W_j`, and the feature means used to center the intercept stay restricted to `y_j`'s rows. Slopes then solve the centered system described under *Target gaps* in the docstring's Notes. `W` is the `weight_sum` reported on every row. In the default mode, with coefficients solved on the solve schedule:

```math
\begin{aligned}
W' &= \lambda W + w && \text{(weight\_sum, over every row)} \\
W'_j &= \lambda W_j + w && \text{(where } y_j \text{ is present; } \lambda W_j \text{ otherwise)} \\
S'_j &= \frac{\lambda W_j S_j + w\, z z^\top}{W'_j}, & \eta'_j &= \frac{\lambda W_j \eta_j + w\, z\, y_j}{W'_j} \\
\texttt{ridge\_scale="mean":}\quad &(S_j + P)\,\beta_j = \eta_j + P \beta_0 && (P = \mathop{\mathrm{diag}}\nolimits(0, p_1, \dots, p_k)) \\
\texttt{ridge\_scale="sum":}\quad &(W_j S_j + p \cdot \text{ridge} \cdot m_j I)\,\beta_j = W_j \eta_j + p \cdot \text{ridge} \cdot m_j \beta_0 && (p = \text{cumulative decay},\; m_j = \tfrac{\sum \lambda^a w}{\sum \lambda^a},\; \beta_0 = \texttt{coef\_prior}) \\
\texttt{evidence=True:}\quad &\max_{\alpha, \lambda}\; \log p(y \mid \alpha, \lambda), \qquad \text{pred\_std} = \sqrt{\frac{1}{\alpha} + z^\top \Sigma z}
\end{aligned}
```

Under `ridge_scale="sum"`, `ridge` counts rows of the stream's own size. Here `m_j` is the mean weight of the rows that taught target `j`, each counted by its decay since (`λ^a`). Weights times any constant give the same fit, and at weights of 0 and 1 `m_j` is exactly 1.

**Variance-relative default ridge (`ridge_factor`).** When `ridge` is left unset with `standardize=False` and `ridge_scale="mean"`, each slope penalty scales with its feature variance: $`p_i = \texttt{ridge\_factor} \cdot c_{ii}`$ (default `ridge_factor=1e-6`, where $`c_{ii}`$ is feature $`i`$'s centered variance, or raw second moment without an intercept). That makes default fits scale-equivariant across arbitrary feature units and drops zero-variance columns (coefficient `0`). Passing an explicit `ridge` puts `ridge` in raw squared units ($`p_i = \text{ridge}`$), or dimensionless correlation units when `standardize=True`.

**Bound warm-up gate and `se_coef` (`error_inflation_form`).** Under the default `error_inflation_form="bound"`, `ewridge` withholds predictions while estimation-error inflation exceeds `max_error_inflation` (default $\sqrt{2}$), keeping `min_weight=0`. Under `"bound"`, `emit_se_coef` reads the deflated noise standard deviation $\sqrt{S}$ rather than the predictive scale $\varepsilon \sqrt{S}$. That removes leverage inflation on coefficient standard errors during warm-up while keeping `sigma`, `zscore`, drift detectors, and conformal intervals on the predictive scale $\varepsilon \sqrt{S}$.

#### Example

**Fit a grid of half-lives and ridge penalties in one pass.** Each half-life maintains its own Gram, and each `ridge` value runs one additional solve on that Gram. Here a true slope drifts linearly from 1 to 3 across 20,000 rows, and four grid points track it:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a slope on x drifting linearly from 1 to 3 over 20,000 unit-spaced rows.
rng = np.random.default_rng(1)
n = 20_000
x = rng.standard_normal(n)
slope = 1.0 + 2.0 * np.arange(n) / n
y = slope * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("drift.parquet")

# Fit all four (half_life, ridge) combinations in a single spec and pass.
drift = rp.spec.ewridge(
    "drift", targets=["y"], features=["x"], clock="t", gap_cap=10.0,
    half_life=[200.0, 20_000.0],   # two half-lives -> two independent Grams
    ridge=[1e-6, 0.1],             # two ridges solved from each Gram -> four grid points
)
bank = rp.ModelBank([drift])
bank.fit(pl.scan_parquet("drift.parquet"))   # learn all rows without materializing output
# Compare the final true slope with each grid point's estimate.
print(f"the true slope at the last row: {slope[-1]:.2f}")
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"half-life {r['instance']}, ridge {r['ridge']:g}: slope {r['coef']:.2f}")
```

```text
the true slope at the last row: 3.00
half-life @h200, ridge 1e-06: slope 2.98
half-life @h200, ridge 0.1: slope 2.71
half-life @h20000, ridge 1e-06: slope 2.11
half-life @h20000, ridge 0.1: slope 1.92
```

The `200`-row half-life tracks the final slope closely (`2.98` versus `3.00`), whereas the `20,000`-row half-life averages over the entire stream where the slope hovered near `2`. Adding `ridge=0.1` divides each slope by roughly `1 + 0.1/var(x)` (here `1.1`) because `ridge` adds directly to the feature variance in the normal equations.

#### See also

Guides for configuring `ewridge`:

- Fit grids of `ridge` values and `feature_sets` from one shared Gram in [Grids, instances and slots](../explanation/grids-and-instances.md#how-a-grid-shares-its-work).
- Control solve frequency with `solve_every` and `max_rows_between_solves` in [Choose when `ewridge` solves](../how-to/choose-when-ewridge-solves.md).
- Initialize from a previous fit using `coef_prior` and `ridge_scale="sum"` in [Start from a prior fit](../how-to/start-from-a-prior-fit.md).
- Blend each new session toward a long-run fit with `session_shrink` and `long_half_life` in [Blend each session with the long run](../how-to/blend-each-session-with-the-long-run.md).
- Accelerate wide feature sets with `gram_block_rows` and `gram_threads` in [Fit hundreds of features](../how-to/fit-hundreds-of-features.md).

Related models and offline tools:

- [`rls`](#rls--recursive-least-squares): exact recursive least squares with half the precision loss on near-collinear designs.
- [`huber`](#huber--robust-regression): running sums of the same shape with residual-based outlier down-weighting.
- [GRAM.md](../GRAM.md): extract, pool, and solve saved Grams offline.

#### Notes

**Empirical Bayes (`evidence=True`).** With decay off and `evidence=True`, `ewridge` matches scikit-learn's `BayesianRidge` in both fitted coefficients and predictive standard deviation `pred_std_<t>`. Parity holds under both the scale-invariant default `evidence_prior=0.0` (exact maximum marginal likelihood) and scikit-learn's `1e-6` prior (which scales with target variance).

**Exact OLS parity and memory.** With decay off and `ridge=0`, `ewridge` computes ordinary least squares over all seen rows in any order, matching `numpy.linalg.lstsq` to `2e-13` forward or backward. On `6M` rows × `20` features streamed from Parquet, peak memory reached `1.4 GB` compared to `3.97 GB` for `lstsq`.

**Linear equality constraints (`constraints=(R, r)`).** Passing a full-row-rank `q × k` matrix `R` and length-`q` vector `r` constrains the `k` slopes to satisfy `R β_slopes = r` while leaving any intercept free. Both `ewridge` and `rls` solve the constrained quadratic program by exact null-space projection `β_c = β_u − A Rᵀ (R A Rᵀ)⁻¹ (R β_u − r)`. Both project `se_coef`, `error_inflation`, and `support_coef` via `A_c = A − A Rᵀ (R A Rᵀ)⁻¹ R A`, preserving exact parity between `rls` and `ewridge(ridge_scale="sum")`. In TOML or JSON, write `constraints = { matrix = [[...]], rhs = [...] }`. Equality constraints cannot be combined with `feature_sets`, `coef_min`, `coef_max`, or `coef_sum`, and are refused if `R` is rank-deficient or if `q < 1` or `q > k`.

**Box bounds and fixed slope sums (`coef_min`, `coef_max`, `coef_sum`).** Passing slope bounds (`coef_min` and `coef_max`, as scalars or per-feature lists using `-inf`/`inf` for unbounded entries) or a fixed sum (`coef_sum`) solves a constrained ridge quadratic program in original feature units, even when `standardize=True`. A warm-started primal active-set solver runs on `ewridge`'s solve schedule and leaves the intercept unconstrained when `fit_intercept=True`. Setting `coef_min=0.0, coef_sum=1.0` fits simplex-constrained convex combinations directly. Each solve starts from the last fit only where every direction of the features has enough spread for the answer not to depend on it (two features correlated below about 0.99999). Between features closer than that, it starts from where the ridge and the priors pull to, or from zero. The split between them is then the same whatever fit came before.

Under box or sum constraints, `ewridge` keeps `min_weight` at `0` and gates readiness on the unconstrained `max_error_inflation` over the same moments. Because the constrained fit projects the unconstrained estimate onto a convex set containing the true coefficients (in the Gram's metric), its estimation error cannot exceed the unconstrained error. A bare row-per-unknown count says nothing about conditioning, whereas checking the unconstrained noise gate requires one `k × k` factorization per solve. A zero-variance feature takes the value in its box closest to `0` (or to `coef_prior` when set), and the remaining features satisfy `coef_sum` without it—matching how linear equality constraints drop constant columns. If the Hessian is singular (collinear features at `ridge = 0`), the solver starts from the projection of zero so `rheon.gram.solve` stays deterministic across Grams, incrementing `solve_failures`. A solve that ends short of its optimality conditions, each read in its own coefficient's scale, increments `solve_failures` identically; one that ends off the sum also keeps the previous fit. Because active constraint sets depend on the data, `support_coef` is omitted, and `emit_se_coef`, `emit_robust_se`, `emit_error_inflation`, `emit_influence`, `feature_sets`, and `constraints` are refused.

**Hierarchical shrinkage (`prior_from`, `prior_weight`, `prior_include_intercept`, and column `coef_prior`).** Setting `prior_from="<parent>"` with a positive `prior_weight` shrinks a child `ewridge` spec toward a parent spec in the same `ModelBank` (for example, shrinking per-ticker models toward a sector or market model). Under `standardize=False`, the sum-scale normal equations add `prior_weight * w̄ * D_prior * (β − β_parent)`. `D_prior` is `I` when `prior_include_intercept=True` (the default) and `diag(0, 1, ..., 1)` when `prior_include_intercept=False`. `w̄ = Σ λ^age w / Σ λ^age` is the decayed mean weight of the rows the target's fit is read from, those inside the window under a `window_size`. Because that penalty acts in raw feature units, a slope shifts from the parent toward the child once `W · var(x_i)` exceeds `prior_weight · w̄`. `W / w̄` is a count of rows, so multiplying every weight by one constant moves no fit, and `w̄` is exactly `1` while every weight is `0` or `1`. Thus `prior_weight` acts like a row count for unit-variance features, while a feature of spread `0.01` requires `10⁴` times as many rows. Under `standardize=True`, shrinkage acts on standardized coordinates `[β₀ + m·β, s∘β]`, making `prior_weight` act as a consistent row count in every unit. Zero-variance columns inherit the parent's slope directly. When a child group has little or zero weight `W`, it borrows smoothly from the parent and predicts from its first row. `min_weight` defaults to `0`, falling back to one row per unknown whenever the parent supplies no prior for a solve. A parent supplies one for a target only where it would itself predict it: past its own `min_weight` and `min_settled_frac`, and with its noise gate open at its own `max_error_inflation`. While that gate is shut the child is its plain fit, withheld where the same spec alone would be, since the parent's coefficients are then mostly estimation error. A `glm` parent's gate reads each row, and coefficients belong to no row, so the mean of its ratio over the rows learned decides.

Within each chunk, the bank evaluates parent specs before children in topological order. Predictions on row `t` never see row `t`'s target from either spec, and after row `t` the child solves toward the parent's post-row-`t` coefficients on its own solve schedule. Parent and child must share identical `targets`, `features` (in the same order), and `fit_intercept`. The parent must fit linear coefficients on a single decay and ridge combination and cannot have a shorter `embargo` or looser `label_clock` than the child. Without a clock, an embargo counts rows per group, so a grouped child with an embargo must pair with a parent using the same `group`. Otherwise an ungrouped parent would release targets early and leak them into its coefficients. With formula targets over window operators, parent and child must share the same `group`, `clock`, and clock policy. On any row behind the parent's clock—such as a skipped stale row or a zero-weight row—the parent has already learned future targets, so the child ignores the parent prior on that row.

Passing a column name to `coef_prior="<col>"` with `prior_weight` reads a row-varying prior vector from a `List(Float64)` column instead of a parent spec. Each row's prior represents the prior *after* that row and may incorporate that row's target. Under `embargo`, `label_clock`, or a formula target, every held row retains its own prior until release rather than taking the releasing row's prior, preventing leakage before the target is known. Under a finite `half_life`, `prior_weight` stays undecayed while data weight `W` decays with the clock, so `ewridge` solves at `W` decayed to the predicted row's clock. It solves again whenever elapsed clock moves `W / (W + prior_weight · w̄)` past the solve schedule. Both `prior_from` and column `coef_prior` compose with `standardize=True`, `fit_intercept=False`, `ridge_scale`, `window_size`, linear `constraints`, and box/sum bounds (`coef_min`, `coef_max`, `coef_sum`), and incorporate the prior precision into `se_coef`, `error_inflation`, and `support_coef`. Both are refused alongside `feature_sets`.

**Conditioning limit on NIST reference datasets.** On NIST's hardest datasets solvable via normal equations in double precision, correlation condition numbers reach `2.7e6`, well inside `ewridge`'s conditioning ceiling. On `Filip` (a degree-10 polynomial conditioned at `1.5e16`), `ewridge` detects the rank loss and withholds the fit, whereas `rls` preserves `7` accurate digits by rotating the design instead of squaring it. See the docstring's Notes for the exact conditioning threshold and check.

### `rls` — recursive least squares

*API:* [`rheon.spec.rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) — *Rust:* [`rls.rs`](../../crates/rheon-core/src/rls.rs) — *Outputs:* [fields](../OUTPUTS.md#rls)

Square-root recursive least squares that updates the exact decayed least-squares solution on every row.

| property | specification |
|---|---|
| **Use when** | Coefficients must update exactly on every row, or collinear features exceed normal-equation precision; prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when a steady ridge should hold collinear features. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef` (all targets share one factor and learn only when every target is non-null). |
| **Cost & state** | $O(k^2)$ Givens rotation update per row; $O(k^2)$ Cholesky factor plus per-target coefficient vectors. |
| **Decay & window** | `half_life` decays sums `A` and `b` (and the prior `delta * I`, where one is given), a long gap to a quarter row a coefficient at the least; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); `max_error_inflation` is a start gate, `sqrt(2)` by default. |

Use `rls` when coefficients must update on every single row or when feature designs are heavily collinear. It updates a Cholesky factor via rotations in `O(k²)` per row for `k` features, whereas `ewridge` solves a `k × k` system periodically. By default it has no prior: the fit is plain decayed least squares. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when a steady ridge should hold collinear features, and use [`huber`](#huber--robust-regression) with `ridge_scale="sum"` when you want sum-scale ridge regression with Huber robustness.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls), and output fields in [OUTPUTS.md](../OUTPUTS.md#rls). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`A` and `b_j` store decayed sums (rather than means) of `z zᵀ` and `y_j·z`, initialized at `A₀ = delta·I` (corresponding to the textbook prior `P₀ = I/delta`), which is 0 by default. A `delta` above 0 counts rows of the stream's own size, the learned rows' decayed mean weight `m = Σ λ^a w / Σ λ^a` (`a` a row's age). The prior due is `delta · T · m`, `T` the product of the decays since the start. So weights times any constant give the same fit, and at weights of 0 and 1 `m` is exactly 1 ([Weights](../how-to/weight-rows.md)). The engine maintains the Cholesky factor of `A` and folds each row in through Givens rotations (the square-root form):

```math
\begin{aligned}
A' &= \lambda A + w\, z z^\top, & b'_j &= \lambda b_j + w\, y_j\, z, & \beta_j &= A^{-1} b_j \\
A_0 &= \text{delta} \cdot I \; (0 \text{ by default}), & b_{j,0} &= \text{delta} \cdot \beta_{0,j}, & \beta_{0,j} &= \texttt{coef\_prior} \; (0 \text{ by default})
\end{aligned}
```

**A long gap leaves a quarter row a coefficient.** Decay scales `A` and `b_j` alike, so a gap leaves the coefficients as they were and takes their precision. Decayed in full over many half-lives, `A` would hold nothing, and the next rows would be fitted exactly: `m` rows after the gap the squared error is about $`f/(m - f - 1)`$ times the noise's variance, for `f` free coefficients (the unknowns less any `constraints`). So `λ` stops where it would take the count of rows held through `L`:

```math
\lambda = \begin{cases} 2^{-\Delta t / H} & \text{where } 2^{-\Delta t / H}\, n \ge L \\ L / n & \text{otherwise} \end{cases}
\qquad n = \frac{W}{m}, \qquad L = \min\!\Big(\frac{f}{4},\ \frac{n_{\text{kish}} - 1}{2}\Big)
```

- **Why a quarter.** Keep the old fit at weight $`p`$ in each direction. After $`j`$ rows of weight $`w`$, the new rows' noise adds $`j w^2 / (p + j w)^2`$ of its variance there, at most $`w / (4p)`$. Over $`f`$ directions that is at most one row's noise when $`p`$ is $`f/4`$ rows. The size of a row to come is taken as the mean weight $`m`$, and its features as spread like those before the gap, whatever their covariance is. Rows that differ can add more. On ten features (200 streams, a gap of 20 half-lives) the worst row after the gap reads 0.96 of the noise's variance, and 19.9 where every feature is ten times larger after the gap. The full decay reads 173 and 209.
- **Why the second term.** Rows of equal weight, evenly spaced, have $`(n_{\text{kish}} - 1)/2 = \lambda n`$, which is what one more such step leaves. So on an even clock at equal weights every step keeps the half-life you asked for, however short, and only a step longer than those before it is stopped. On uneven steps or weights a memory near $`f/4`$ rows is lengthened. On ten features with exponentially distributed steps, 59% of the steps are stopped at a half-life of one mean step, 8% at three and none at 20.
- **What it costs.** Where the coefficients changed over the gap, the old rows are a fifth of the fit after $`f`$ new ones and fade from there. Use `session_gap="reset"` where a gap means a new regime.

**No prior by default.** `delta = 1` says that one row in which every feature is 1 and the target is 0 has already been seen. That is a statement about the units. With features measured in ten-thousandths the row is worth 10⁸ of theirs, so their slopes stay at 0 for the whole stream. With a target at a level of 100 it pulls the intercept down by `100/(n + 1)`. On three features with slopes 1, −0.5 and 0.25 and noise of 0.05 (200 streams, no decay, rows 20 to 100), the prediction's error in noise standard deviations is:

| stream | `delta = 1` | default |
|---|---|---|
| as it is | 0.69 | 0.29 |
| target + 100 | 51 | 0.29 |
| features × 10⁻⁴ | 23 | 0.29 |
| features × 10⁴ | 0.29 | 0.29 |

A prior of one row of each feature's own spread would remove the units, but not the bias: it holds a slope back by `slope/(n + 1)`, which is small beside the noise only where the signal is. So the default is none, and the [noise gate](../explanation/warm-up-and-readiness.md) withholds the first rows instead, until more than `2k + 1` rows have been learned for `k` coefficients.

**A direction the rows do not excite.** Without a prior nothing stands in for a feature that has held one value since the start, or that is a combination of those before it. Its pivot in the factor is 0, its coefficient is 0, its `se_coef` and robust errors are null, and the intercept or the other features carry its part. In exact arithmetic that is all there is to it. In doubles, what such a feature leaves in each row once the features before it are taken out is rounding. Rotated into the factor, it builds a pivot: 2 units in the last place of the column after 100 rows, 370 after a million, 1,925 at a half-life of 1,000 rows. The coefficient would then be one rounding over another. So a row's entry is set to 0 as it is rotated in where

```math
|z_j| \le \min\!\left(8\,(j+1)\,(D+1)\,\varepsilon,\; \sqrt{\varepsilon}\right) \sqrt{h\, A_{jj}}, \qquad \varepsilon = 2^{-52}, \qquad h = 1 - \prod_{m<j} c_m^2
```

`z_j` is what is left of the entry, `c_m` the cosines of the rotations before it, and `h` the row's leverage in the features before `j`. The most a row inside their span can hold in column `j` is $`h A_{jj}`$, and the factor in front is a row's rounding as a share of that. A row takes `j + 1` rotations, each rounding by at most 8 units in the last place, against entries that carry the rounding of `D` rows. A row of weight `w` beside a held weight `W` leaves the share `W / (W + w)` of what they carried and adds its own. So `D` becomes `D · W / (W + w) + 1`, about the rows the fit holds. It is one number of state beside the factor, because a gap in the clock takes the weight and leaves the rounding. No unit enters the test, and `D` starts or withholds nothing. A feature is read down to a spread of about `1e-12` of its level with 100 rows held, so a trend on epoch seconds needs no origin subtracted.

A feature that moved and then holds one value keeps its slope while its sums decay with the rest. After some 2,100 half-lives they leave the range of a double, where they stop decaying and their quotient means nothing. The pivot is then set to 0, and the feature has no coefficient until it moves again.

Merging shards without decay sums the matrices `A` themselves, which hold half the digits of the factor. A merged fit therefore reads a feature as constant where its spread is under about `1.5e-8` of its level, whatever each shard had read.

Where a prior is given, it sits inside the factor, and changing it there costs `k` rank-1 updates, `O(k³)`. So the factor keeps the prior at the mean weight it was last sized at, `m_s`, and re-sizes it to `m` only when the difference could show. That is when `√delta · T · |m − m_s| / m` exceeds `0.001 · √(W / m)`, `W` the learned rows' decayed weight. That keeps each prediction within about `0.001` of its own standard error of the one a prior re-sized on every row gives. At weights of 0 and 1, or all equal, `m` never moves and nothing is re-sized. On streams of uneven weight most re-sizes fall early, while the prior is still a large share of the fit: the threshold grows with `√W` as the prior's share `T` falls. Over 100,000 rows of five features at log-normal weights, counted in instructions, `rls` costs 1.02 times what an absolute prior costs at a half-life of 200, and 1.03 times without decay.

#### Example

**`rls` matches `ewridge(ridge_scale="sum")` solved on every row to better than `1e-9`.** Here `delta` plays the role of `ridge` on a stream whose slope drifts from 1 to 2:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 0.5 + slope * x0 - x1 + noise with slope drifting from 1 to 2.
rng = np.random.default_rng(2)
n = 5_000
x0, x1 = rng.standard_normal((2, n))
y = 0.5 + (1.0 + np.arange(n) / n) * x0 - x1 + 0.3 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x0": x0, "x1": x1, "y": y}).write_parquet("rls.parquet")

# Compare rls directly against sum-scale ewridge solved on every row.
common = dict(targets=["y"], features=["x0", "x1"], clock="t", gap_cap=10.0, half_life=300.0)
specs = [
    rp.spec.rls("rls", delta=2.0, **common),                      # fading prior A_0 = 2*I
    rp.spec.ewridge("sum", ridge=2.0, ridge_scale="sum",          # matching fading prior on sum scale
                    max_rows_between_solves=1, **common),         # solve every row
]
out = pl.scan_parquet("rls.parquet").rheon.fit_predict(specs).collect()
# Check maximum prediction difference and inspect final rls coefficients.
gap = (out["rls"].struct.field("pred_y") - out["sum"].struct.field("pred_y")).abs().max()
print(f"the two predictions differ by less than 1e-9 on every row: {gap < 1e-9}")
print("planted at the last row: [0.50, 2.00, -1.00]")
print("rls's coefficients at the last row:", [round(c, 2) for c in out["rls"].struct.field("coef").drop_nulls()[-1]])
```

```text
the two predictions differ by less than 1e-9 on every row: True
planted at the last row: [0.50, 2.00, -1.00]
rls's coefficients at the last row: [0.52, 1.92, -0.99]
```

#### See also

Alternatives and multi-target notes:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): equivalent fit under `ridge_scale="sum"` solved on a schedule, with a mean-scale default `ridge` that avoids wind-up (see *Wind-up* in `rls`'s docstring Notes).
- [`huber`](#huber--robust-regression): sum-scale ridge regression with Huber outlier down-weighting.
- [`kalman`](#kalman--random-walk-β-dynamic-linear-model): explicit random-walk coefficient drift.
- [Fit targets that go missing on different rows](../how-to/fit-targets-that-go-missing-on-different-rows.md): because `rls` shares one factor across targets, it learns a row only when every target is non-null.

#### Notes

**Reference parity and numerical stability.** `rls` agrees with `ewridge(ridge_scale="sum")` solved on every row to better than `1e-9` at weights all equal (and at weights of 0 and 1), until a gap long enough to reach `L`, where `ewridge` decays in full. At uneven weights it agrees within the re-size rule's share of the standard error above, as `ewridge` adds the prior at the exact `m` on each solve. On unit-weighted row clocks, it agrees with padasip's `FilterRLS` (which updates `P` directly) to `1.6e-14` relative error. On NIST's `Filip` degree-10 polynomial (correlation condition number `1.5e16`), `rls` retains `7` accurate digits where `ewridge` withholds the fit, because Givens rotations update the triangular factor directly instead of squaring `zᵀz`.

### `lasso` — lasso path, its penalty chosen as it runs

*API:* [`rheon.spec.lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) — *Rust:* [`lasso.rs`](../../crates/rheon-core/src/lasso.rs) — *Outputs:* [fields](../OUTPUTS.md#lasso)

Online lasso and elastic-net regularization path with automatic per-row penalty selection.

| property | specification |
|---|---|
| **Use when** | You want sparse L1 or elastic-net coefficients across a `penalties` grid with automatic online penalty selection; use [`ftrl`](#ftrl--online-logistic-regression) for $O(k)$ sparse logistic streams. |
| **Inputs & outputs** | `targets`, `features`, `penalties` → `pred_<t>__p<penalty>`, `resid_<t>__p<penalty>`, `penalty_selected_<t>`, `coef`. |
| **Cost & state** | $O(k^2)$ Gram update + scheduled coordinate descent across path; $O(k^2 + P k)$ state per target. |
| **Decay & window** | `half_life` decays sums and selection error (unless `select_half_life` is set); supports snapshot `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); `max_error_inflation` is opt-in. |

Use `lasso` when you want sparse regression models where weak features drop to exact zero. Every penalty in `penalties` emits a prediction, and `penalty_selected_<t>` tracks whichever penalty has the lowest exponentially weighted out-of-sample squared error so far, reusing the same Gram. Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for dense ridge fits, and [`ftrl`](#ftrl--online-logistic-regression) for sparse logistic regression on `0/1` targets.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso), and output fields in [OUTPUTS.md](../OUTPUTS.md#lasso). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`lasso` accumulates the same centered running sums as `ewridge`. On each scheduled solve, it runs warm-started coordinate descent across `penalties` on standardized moments. Where `C` tells every feature apart, each penalty starts from its own solution at the previous solve. On fewer rows than features, or with a repeated feature, each starts from the previous penalty's solution instead, so a windowed fit holds nothing of the rows the window has dropped. The first penalty of a windowed fit is reached from the one at which every slope is 0, through penalties each 3 times the next. At a penalty near 0 a window holding about as many rows as there are parameters serves nearly unbounded errors. Over 50 features and rows one clock unit apart, `window_size=52` serves a fit of 51 rows for 51 parameters, with none to spare. The squared error averaged 15,509 there at 0 and 4.6 at 0.1. That is the optimum's own error, not a fault of the descent, and it climbs steeply as the window fills up to the parameter count. Give a larger penalty, a longer window, or a path of penalties and serve the selected one. Let `C` be the feature correlation matrix, `s_i` the standard deviation of feature `i`, and `c_i = cov(x_i, y)/s_i`. Here `b_i = β_i·s_i` is the standardized slope, and `s_y` is the target spread (standard deviation with an intercept, or root mean square without one). Each coordinate pass steps every `i`:

```math
\begin{aligned}
\rho_i &= c_i - \sum_{j \ne i} C_{ij} b_j \\
b_i &= \frac{\mathop{\mathrm{soft}}\nolimits(\rho_i,\; l \cdot \text{l1\_ratio})}{C_{ii} + l \cdot (1 - \text{l1\_ratio})}, \qquad \mathop{\mathrm{soft}}\nolimits(v, t) = \mathop{\mathrm{sign}}\nolimits(v)\max(\lvert v \rvert - t,\, 0) \\
\text{stop} &\text{ when } \max_i \lvert \Delta b_i \rvert < \text{tol} \cdot \max\!\bigl(s_y,\; \max_i \lvert c_i \rvert\bigr) \text{ or after } \texttt{max\_iter} \text{ sweeps} \\
\beta_i &= \frac{b_i}{s_i}, \qquad \beta_0 = \bar{y} - m^\top \beta
\end{aligned}
```

Without an intercept, moments are uncentered, features scale by root mean square, and no intercept is computed. Under `positive=True`, slope updates clamp at zero (`max(ρ_i − l·l1_ratio, 0)`) while leaving any intercept unconstrained.

#### Example

**Track an entire penalty path and read the online winner on every row.** Here 3 of 20 features drive the target, and the selected penalty recovers exactly those three nonzero slopes. A penalty is a threshold in the target's units, so the grid is written as multiples of the target's standard deviation:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Generate 20 features where only x0, x1, and x2 have nonzero true slopes.
rng = np.random.default_rng(3)
n, k = 5_000, 20
x = rng.standard_normal((n, k))
y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 1.0 * x[:, 2] + rng.standard_normal(n)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(x, schema=names).with_columns(y=y).write_parquet("wide.parquet")

# The target's standard deviation, the unit the penalties are stated in.
sd = pl.scan_parquet("wide.parquet").select(pl.col("y").std()).collect().item()

# Fit four decreasing penalties together and select the lowest-error penalty online.
las = rp.spec.lasso(
    "las", targets=["y"], features=names,
    half_life=float("inf"),                  # equal weight on every row
    penalties=[m * sd for m in (0.1, 0.03, 0.01, 0.003)],   # strongest to weakest
)
bank = rp.ModelBank([las])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("wide.parquet")))   # stream output chunks
# Inspect the final selected penalty and its surviving nonzero slopes.
chosen = out["las"].struct.field("penalty_selected_y")[-1]
slopes = bank.coef().filter(pl.col("penalty") == chosen, pl.col("term") != "intercept")
kept = slopes.filter(pl.col("coef") != 0.0)
print(f"penalty in force at the last row: {chosen / sd:.2f} times the sd of y")
print("planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0")
print(f"coefficients left nonzero: {kept.height} of {slopes.height}:",
      {r["term"]: round(r["coef"], 2) for r in kept.iter_rows(named=True)})
```

```text
penalty in force at the last row: 0.01 times the sd of y
planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0
coefficients left nonzero: 3 of 20: {'x0': 1.97, 'x1': -1.45, 'x2': 0.99}
```

#### See also

Related models and path-tuning guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): dense ridge regression on the same running sums.
- [GRAM.md](../GRAM.md): offline `rheon.gram.lasso_path` running identical coordinate descent on a saved Gram.
- [`ftrl`](#ftrl--online-logistic-regression): sparse online logistic regression for `0/1` targets.
- [Forget rows past a window](../how-to/forget-rows-past-a-window.md): hard windows cut both sums and selection errors at the same boundary so a feature constant inside the window receives an exact zero slope.
- [Choose columns on the lasso path](../how-to/choose-columns-on-the-lasso-path.md): scaling `penalties` to target spread, ranking across all past residuals, and adjusting iteration counts.

#### Notes

**Online penalty selection evaluates every prediction, including rows withheld by `min_weight`.** Skipping warm-up rows in the selection metric would make the chosen penalty depend on `min_weight`. Across 50 random seeds (`6` penalties, `t(4)` noise, `3,000` rows), gating the selection metric changed the chosen penalty relative to `min_weight=0` on `6` seeds at default `min_weight` and `13` at `min_weight=50`.

**Reference parity.** With decay off, every point on `lasso`'s path matches statsmodels' elastic net on the same rows: at penalty `0.1` with a pure-noise third feature, coefficients match within `1e-7` and both zero the noise column. At penalty `0`, predictions match NumPy least squares within `1e-6`. Every solution is verified against Karush-Kuhn-Tucker optimality conditions, and `rheon.gram.lasso_path` is checked against scikit-learn's `enet_path`.

### `kalman` — random-walk-β dynamic linear model

*API:* [`rheon.spec.kalman`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman) — *Rust:* [`kalman.rs`](../../crates/rheon-core/src/kalman.rs) — *Outputs:* [fields](../OUTPUTS.md#kalman)

Dynamic linear regression whose coefficients drift as random walks, tracked by a Kalman filter.

| property | specification |
|---|---|
| **Use when** | Slopes drift as random walks at per-coefficient speeds, revert toward zero, need EKF/UKF links, or need fixed-lag smoothing; use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for steady slopes. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`, optional `smoothed_coef`, `forecast_<h>_<t>`, `loglik_<t>`, `mahal_<t>`. |
| **Cost & state** | $O(k^2)$ per-row filter step ($O(k^3)$ for `"merwe"` UKF); $O(k^2)$ covariance (+ $L k^2$ smoother ring). |
| **Decay & window** | `half_life` decays noise & scaler while `coef_half_life` drives slope drift; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); row 0 (and leading null targets) emits `below_warm_rows` even under `min_weight=0`; `max_error_inflation` opt-in; nonlinear links can withhold `not_identified`. |

Use `kalman` when individual coefficients drift at their own speeds—faster than a single exponential half-life can track—or when unsupported coefficients should revert toward zero (`revert_half_life`). Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for coefficients that stay steady over a half-life, and [`rls`](#rls--recursive-least-squares) for exact least squares with a fading prior.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman), and output fields in [OUTPUTS.md](../OUTPUTS.md#kalman). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes). Here `half_life` decays the observation-noise estimate and feature standardization, while `coef_half_life` governs how quickly each coefficient can drift.

**Multi-horizon predictions (`forecast_spans`).** Setting `forecast_spans` emits predictions at each clock horizon `Δ` ahead of the current row, holding the current row's features fixed with no intervening observations. `forecast_<h>_<t>` gives the expected prediction, `forecast_sum_<h>_<t>` gives its integral over `[0, Δ]`, and `forecast_var_<h>_<t>` gives its variance after propagating the posterior covariance across `Δ`. At `Δ = 0`, `forecast_<h>_<t>` equals `pred_<t>`. Under a plain random walk, predictions stay flat with `Δ` while variance grows (under `coef_half_life`, up to the prior cap `p0`). With `revert_half_life`, predictions decay toward zero while variance widens. Against `filterpy` on identical unstandardized rows with known observation noise, all three fields match to `1.4e-15`.

#### The update

For each target `j`, `β_j` holds the coefficients and `R_j·P_j` their posterior covariance. `P_j` is stored in units of the observation noise `R_j` (or fixed `obs_var` when supplied). `R_j` tracks the exponentially weighted mean of each row's normalized squared innovation (`e² / v`, counting one per row) so the predictive variance `R_j·v` stays calibrated across varying leverage and row weights. Let `z̃` denote `z` standardized by prior running means `m` and standard deviations `s`, i.e., `[1, (x − m)/s]` (or `x/r` using root mean square `r` without an intercept), or raw `z` under `standardize=False`. Let `d` be the row's capped clock step (at `gap_cap`), `κ_i` be coefficient `i`'s `revert_half_life`, `φ_i = 2^(−1 / κ_i)` (`1` when `κ_i = ∞`), and `Φ = diag(φ_i^d)`.

State ageing runs on every row by `d` alone — observed and null-target rows age `β_j` and `P_j` identically — before the observation update:

```math
\begin{aligned}
\beta_j &\leftarrow \Phi \beta_j && \text{(reversion, every row)} \\
P_j &\leftarrow Q \mathop{\mathrm{diag}}\nolimits\!\bigl(\lambda_m'\bigr) Q^\top, \quad \lambda_m' = \begin{cases} \min\!\bigl(2^{d / h_m}\,\lambda_m,\, p_0\bigr) & \lambda_m < p_0 \\ \lambda_m & \lambda_m \ge p_0 \end{cases} && \text{(discount form, } \texttt{coef\_half\_life}\text{)} \\
P_j &\leftarrow \Phi P_j \Phi + Q \odot \mathop{\mathrm{ou}}\nolimits(d), \quad \mathop{\mathrm{ou}}\nolimits_i(d) = \begin{cases} d & \kappa_i = \infty \\ \dfrac{1 - \varphi_i^{2d}}{1 - \varphi_i^2} & \kappa_i < \infty \end{cases} && \text{(explicit } \texttt{q}\text{, with } Q_i = q_i / R_j\text{)} \\
v &= \tilde{z}^\top P_j \tilde{z} + \frac{1}{w}, \qquad K = \frac{P_j \tilde{z}}{v} && \text{(innovation variance and gain)} \\
\beta_j &\leftarrow \beta_j + K(y_j - \tilde{z}^\top \beta_j), \qquad P_j &\leftarrow P_j - K \tilde{z}^\top P_j
\end{aligned}
```

**Eigen-direction `p0` capping and explicit `q`.** A row's weight `w` scales observation precision so its observation variance is `R_j / w`. Under `coef_half_life`, discounting multiplies each covariance eigenvalue $\lambda_m$ of the finite-half-life block $P_j = Q \Lambda Q^\top$ by $2^{d / h}$ and caps it at `p0`. When slots carry different half-lives, $P_j$ scales first by $F = \mathop{\mathrm{diag}}\nolimits(2^{d / (2 h_i)})$, while pinned $h_i = \infty$ slots keep $\varphi_i^d$ via block congruence. Before any eigenvalue reaches `p0`, this reduces to plain scaling $F P_j F$ and matches exponentially weighted least squares and `rls(half_life=h)` across regular and irregular clocks. When collinearity leaves an unobserved direction at `p0`, observed directions keep discounting at `coef_half_life`, and a long silence returns to the uncorrelated prior `p0·I`. Under explicit `q`, each non-reverting slot adds `q_i·d` per clock step `d`, while a reverting slot adds the exact Ornstein–Uhlenbeck variance `q_i·(1 − φ_i^(2d)) / (1 − φ_i²)`, which matches `q_i·d` as $\kappa_i \to \infty$ and is additive over any subdivision of a gap. See the docstring's update equation for the absolute-covariance form used when `obs_var` is fixed.

**Row-0 warm-up reason and `revert_half_life` underflow warning.** Even when `min_weight=0`, row 0 (and any leading null-target rows before a target's first observation sizes its prior) withholds predictions with `withheld_reason="below_warm_rows"`. When `revert_half_life` is small enough relative to a clock step that $\varphi^2 = 2^{-2d/\kappa}$ underflows to `0`, `kalman` warns at spec creation (`RheonWarning` on a row clock) or once at runtime (`ReadinessWarning` on an explicit clock) because reversion collapses to zero in one step.

The final covariance subtraction cancels two values of size `P_j` to form the smaller posterior, incurring rounding error around `u·p0` (where `u` is machine unit roundoff). At `p0 = 1e12`, standard covariance updates lose precision to the fourth decimal place. Setting `covariance_form = "square_root"` stores `P_j` as an upper-triangular factor `P_j = C Cᵀ` and updates `C` column by column via Carlson's algorithm (`f = Cᵀz̃`, `a_0 = 1/w`, `a_j = a_{j−1} + f_j²`):

```math
C_j \leftarrow \sqrt{\frac{a_{j-1}}{a_j}}\, C_j - \frac{f_j}{\sqrt{a_{j-1} a_j}} \sum_{i < j} C_i f_i
```

Because `C` has magnitude `√p0`, rounding drops to `u·√p0`. Use `"square_root"` for vague priors (`p0` around `1e8` or larger). On arm64, square-root steps take `1.14`–`1.72×` standard runtime without drift, and `2.4`–`16×` with `coef_half_life` or `q` (`5`–`50` coefficients, updating `C` per coefficient). At `p0 = 1e15`, it matches statsmodels' exact diffuse Kalman filter to `3.3e-13`, whereas standard covariance form drifts by up to `0.78`.

#### Nonlinear observations (EKF and UKF)

Set `filter = "ekf"` (iterated extended Kalman filter) or `filter = "ukf"` (unscented Kalman filter) for nonlinear inverse links `μ = g⁻¹(η)` over the drifting linear index `η = z̃ᵀβ`, with variance `φ V(μ) / w`:

| `family` | `link` (default first) | variance `V(μ)` | target support |
|---|---|---|---|
| `"gaussian"` | `"log"`, `"logit"` | `1` (fixed `obs_var` required) | any finite value |
| `"poisson"` | `"log"` | `μ` | `y ≥ 0` |
| `"binomial"` | `"logit"` | `μ(1 − μ)` | `0 ≤ y ≤ 1` |
| `"gamma"` | `"log"`, `"inverse"` | `μ²` | `y > 0` |
| `"tweedie"` (`var_power = p`) | `"log"`, `"power"` | `μᵖ` (`p > 1`, `p ≠ 2`, default `1.5`) | `y ≥ 0` (`1 < p < 2`) or `y > 0` (`p > 2`) |

Gaussian observations with the identity link are already linear, so `filter = "linear"` is exact and `"ekf"`/`"ukf"` refuse that combination.

State transition `β⁻ = Φβ`, `P⁻ = ΦPΦ + Q ⊙ ou(d)` stays identical under nonlinear observations, running on every row by the clock step `d` alone. `P` is kept on the absolute `η` scale with explicit `q` and per-slope prior `p0`. The intercept prior is diffuse: the first target observation `y` initializes `η = g(μ₀)` with variance `φ V(μ₀) / (w m²)`. Here `μ₀` equals `y` inside the link domain, or the Jeffreys posterior mean `1/(2w)` (for zero counts) or `(wy + ½)/(w + 1)` (for `0` or `1` binomial targets). A first observation past every mean a clipped link gives (a count over `e^30 ≈ 1.07e13`) does not place the level, which waits for the next one. `coef_half_life`, `share_p`, `forecast_spans`, and `covariance_form = "square_root"` are refused under nonlinear filters. Use `dispersion` to set the fixed scale `φ > 0` on non-Gaussian families (where `obs_var` is refused).

- **EKF (`filter = "ekf"`):** Each row depends on `β` only through `η = z̃ᵀβ`, so the posterior mode lies along `P⁻z̃`. It minimizes `min_δ δ²/(2v) + w d(y, g⁻¹(η̃ + δ))/(2φ)` (`v = z̃ᵀP⁻z̃`, unit deviance `d`). Newton steps on observed curvature (falling back to Fisher scoring when non-positive) converge from `δ = 0` to machine precision via backtracking line search inside the link domain—yielding the iterated EKF posterior. Its first Fisher step matches plain EKF: `δ = v m (y − μ̃) / s`, `s = m² v + φ V(μ̃) / w`, `m = dμ/dη`. At the mode, `β ← β⁻ + (δ / v) P⁻z̃` and `P ← P⁻ − s K Kᵀ` with `K = (m / s) P⁻z̃` (`O(k²)` per row, `O(1)` per iteration). For `"log"` and `"logit"`, `η` clips to `±30`: the mean is flat past it, so the step is held to that range, and a row whose best index lies at the clip or beyond teaches only that. It leaves `P` as it was, and the next ordinary row brings the index back. Where Newton steps close too slowly on the mode (a Tweedie target far below its mean, `p > 2`), the sign change of the slope is bracketed and bisected instead. Without iterating, a single linearized step sent mean-50 counts to `4.4e10` on the first prediction and pushed `"inverse"` links into `η ≤ 0`, halting learning permanently.
- **UKF (`filter = "ukf"`):** Propagates sigma points through `g⁻¹(clip(·))` to compute predicted mean `ζ̄`, innovation variance `s`, and cross-covariance `C`. It then sets `β ← β⁻ + K(y − ζ̄)` and `P ← P⁻ − s K Kᵀ` (`K = C / s`). `ukf_noise = "expected"` (default) uses `φ Σ Wm_i V(ζ_i) / w`, while `"plugin"` uses `φ V(g⁻¹(η̃)) / w`.
  - `ukf_rule = "scalar_index"` (default) applies the 3-point Gauss-Hermite rule (`0, ±√3·s`, weights `2/3, 1/6, 1/6`) directly along `η ~ N(z̃ᵀβ⁻, z̃ᵀP⁻z̃)` in `O(k²)` with 3 link evaluations per row. It is feature-order invariant and beat the full rule against the exact posterior on 8 of 9 `k = 2` grid settings and 7 of 9 static MAP settings.
  - `ukf_rule = "merwe"` builds `2k + 1` Wan and van der Merwe scaled sigma points via Cholesky in `O(k³)` with defaults `ukf_alpha = 1`, `ukf_beta = 2`, `ukf_kappa = 0`. Using `ukf_alpha = 1` keeps the center weight at `0` rather than `−10⁶` at `ukf_alpha = 1e-3`.
- **Domain and stability guards:** A UKF row falls back cleanly to iterated EKF (without artificial jitter) whenever Cholesky fails on `P⁻` or a sigma point hits `η ≤ 0` under `"inverse"` or `"power"`. It falls back identically if the UKF posterior index lacks a valid mean or lowers observation likelihood relative to the prior, or where the index, before or after the step, is past the `±30` clip. Both `"inverse"` and `"power"` require `fit_intercept = True`. Rows with non-positive prior index withhold their prediction (`withheld_reason` `not_identified`) while still stepping the filter from the observation's own index.
- **Fixed-lag smoothing:** `smooth_lag` composes directly with `filter = "ekf"` and `filter = "ukf"`, running the RTS backward recursion along the linear state transition over stored filter steps.

#### Prior mean (`coef_prior`) and innovation diagnostics (`emit_loglik`, `emit_mahal`)

Both linear and nonlinear filters accept a prior coefficient mean via `coef_prior`. The linear Gaussian filter supports per-row out-of-sample innovation diagnostics via `emit_loglik` and `emit_mahal`.

- **`coef_prior`:** Sets the prior mean `β_0` per target with shape `(n_targets, k_total)` in original feature units (intercept first when `fit_intercept = True`), with all finite entries. Supported for both linear and `"ekf"`/`"ukf"` filters. Because the prior defines `c_0 + Σ c_i x_i` in caller units, coordinate changes preserve it. Under `standardize = True`, each slope prior acts on raw features until that feature's scale stabilizes, then maps into standardized coordinates while shifting the intercept by `c_i m_i` so predictions stay unchanged. Wherever the intercept prior is diffuse (linear filter without `obs_var`, and all nonlinear filters), the intercept entry is ignored because the first observation anchors the level directly. `revert_half_life` always reverts toward `0` (`β ← Φβ`), never toward `coef_prior`.
- **`emit_loglik` and `emit_mahal`:** Linear Gaussian filter only (refused under `filter = "ekf"`, `filter = "ukf"`, non-Gaussian families, or non-identity links). Evaluated strictly before learning the row from one-step innovation `ν = y − z̃ᵀβ⁻` and innovation variance `S = z̃ᵀP⁻z̃ + R / w`:
  - `loglik_<t> = −½ (ln(2π) + ln(S) + ν² / S)` (Gaussian innovation log-likelihood)
  - `mahal_<t> = |ν| / √S` (innovation Mahalanobis distance in standard deviations, unsquared)

  When `obs_var` is unset, `R` uses the pre-row noise estimate `σ²_j` (never the current row's innovation), so both outputs stay null until `σ²_j` is positive. Both outputs remain null while withheld by a gate, on zero-weight rows, when the target is null or a formula target, on a diffuse intercept's first observation, or while `P` is unsized.

#### The fixed-lag smoother

Setting `smooth_lag = L` emits retrospective coefficient estimates `L` target observations later, incorporating all data seen up to the emitting row. Outputs appear in `smoothed_coef` (same layout as `coef`), `smoothed_se_coef` (when `emit_smoothed_se` is enabled), and `smoothed_for_<t>` (the clock stamp of the earlier row being described). Whereas `coef` uses data only up to that row, smoothed outputs incorporate the next `L` positive-weight observations of that target (zero-weight rows and null targets do not advance the lag).

After observation `t`, the Rauch-Tung-Striebel recursion steps back `L` observations. Let `β_n`, `P_n` denote the filtered state after observation `n`, and `β⁻`, `P⁻` the prior entering `n + 1` through transition `F` (reversion `Φ` plus any standardizer coordinate transform):

```math
\begin{aligned}
G_n &= P_n F^\top \bigl(P^-_{n+1}\bigr)^{-1} \\
m &\leftarrow \beta_n + G_n \bigl(m - \beta^-_{n+1}\bigr) && (\text{from } m = \beta_t) \\
V &\leftarrow P_n + G_n \bigl(V - P^-_{n+1}\bigr) G_n^\top && (\text{from } V = P_t)
\end{aligned}
```

Each backward step uses only observation `n`'s filtered pair and the smoothed pair at `n + 1`, so `L` steps yield the exact smoother for `t − L` given observations through `t`. Gains are computed once per arrival from the next observation's prior, and the backward pass runs only on emitting rows. State holds `L` gain matrices of `k²` entries per covariance (`k` coefficients), validated upfront against `max_state_bytes` (`256 KB` per group by default).

Smoothed estimates never feed back into filtering, so live predictions match the plain filter to the bit. Each smoothed output is written on the row that *completes* the lag (tagged with `smoothed_for_<t>`) rather than on the historical row itself, preventing look-ahead leakage. If fed as a target for the earlier row, attach an `embargo` at least as wide as the lag span on the downstream spec. When the spec itself uses `embargo` or a formula target, one arriving row can release zero, one, or multiple held rows, so `smoothed_coef` and `smoothed_se_coef` become `List(List(Float64))` and `smoothed_for_<t>` becomes `List(<clock>)`. Under `smooth_span`, each target `<t>` receives its own parallel `smoothed_coef_<t>`, `smoothed_se_coef_<t>` (with `emit_smoothed_se=True`), and `smoothed_for_<t>` lists holding only `<t>`'s coefficients without cross-target null padding. `smooth_lag` and `smooth_span` are refused under `covariance_form="square_root"`. Whenever the filter resets continuity (covariance re-sizing, rejected coordinate change, or failed factorization), smoothing stops at the break so earlier observations smooth strictly up to that boundary. Retrieve the final `L` unfinished observations at end of stream via [`bank.smoothed_tail()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.smoothed_tail).

#### Example

**A drifting Kalman slope adapts rapidly to a regime jump that running sums average away.** Here the true slope jumps from 1 to 3 at row 2,000. `kalman` uses `coef_half_life=20.0` while `ewridge` decays with `half_life=200.0`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a slope on x that jumps from 1 to 3 at row 2,000 (1 row per clock unit).
rng = np.random.default_rng(4)
n = 3_000
x = rng.standard_normal(n)
slope = np.where(np.arange(n) < 2_000, 1.0, 3.0)
y = slope * x + 0.5 * rng.standard_normal(n)
pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}).write_parquet("jump.parquet")

# Compare drifting Kalman coefficients against exponentially weighted ridge sums.
common = dict(targets=["y"], features=["x"], clock="t", gap_cap=10.0, half_life=200.0, coef_every=0)
specs = [
    rp.spec.kalman("kalman", coef_half_life=20.0, **common),            # drifting coefficients
    rp.spec.ewridge("ewridge", max_rows_between_solves=1, **common),    # solved on every row
]
out = pl.scan_parquet("jump.parquet").rheon.fit_predict(specs).collect()
# Compare estimated slopes immediately before and after the jump.
for row in (1_999, 2_010, 2_050, 2_200):
    k = out["kalman"].struct.field("coef")[row][1]     # [intercept, slope] after row
    e = out["ewridge"].struct.field("coef")[row][1]
    print(f"row {row}: truth {slope[row]:.0f}, kalman {k:.2f}, ewridge {e:.2f}")
```

```text
row 1999: truth 1, kalman 1.00, ewridge 1.01
row 2010: truth 3, kalman 1.52, ewridge 1.09
row 2050: truth 3, kalman 2.72, ewridge 1.45
row 2200: truth 3, kalman 3.04, ewridge 2.05
```

Ten rows past the jump, `kalman` has closed over a quarter of the gap, and by 200 rows it has fully converged, while `ewridge` is still averaging pre-jump history across its 200-row half-life.

#### See also

Related models and tuning guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): coefficients that remain steady across a half-life.
- [`rls`](#rls--recursive-least-squares): exact match to a zero-drift Kalman filter with fixed noise, `standardize=False`, no `revert_half_life`, `half_life=inf`, and `delta = 1/p0`.
- [`bank.predict()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.predict): applies reversion `Φ` across elapsed clock time since the last learned row when serving.
- [Choose a Kalman filter's drift speed](../how-to/choose-a-kalman-drift-speed.md): setting per-coefficient drift and reversion rates and bounding out-of-sample extrapolation.
- [Scale a feature by its spread](../how-to/scale-a-feature-by-its-spread.md): expressing slopes per current standard deviation under `standardize=False`.

#### Notes

**Under `coef_half_life`, the Kalman gain is independent of the running noise estimate.** Feeding an online noise estimate into the gain weights rows by inverse estimated noise, so a burst of large residuals can distort regression weights severely. In *The noise* (docstring Notes), a zero-drift filter exposed to a burst across one fifth of its first `500` rows pushed slopes to `[-25.5, 33.6]` against the least-squares fit `[4.1, -1.4]`. On the intraday returns of [VALIDATION.md](../VALIDATION.md) section 5, noise-weighted gains gave R² `−0.059` (1-minute) and `−0.075` (5-minute) versus `−0.070` and `−0.101` for noise-independent gains—trading modest volatility-clustering R² for stability against residual bursts.

**Without `obs_var`, the intercept uses a diffuse prior so target level shifts cancel on row one.** The first target observation absorbs its entire innovation into the intercept, matching the exact infinite-variance limit (Durbin and Koopman, *Time Series Analysis by State Space Methods*, §5.2). By contrast, scaling an intercept prior by the online noise estimate absorbs level offsets slowly. At level `1e4` (`coef_half_life=200`, `half_life=300`), predictions remained `0.019`–`0.032` target standard deviations off the unshifted fit across rows `3,000`–`6,000`. Under `coef_half_life` without `obs_var`, neither gain nor prior reads noise scale, making warm-up completely invariant to target units.

**Reference parity.** With `standardize=False`, zero `q`, no `revert_half_life`, and fixed `obs_var=`, `kalman` reduces to exact Bayesian linear regression with ridge penalty `1/p0`, matching river's `BayesianLinearRegression` (no intercept) within `1e-12`. With `standardize=True`, each slope prior waits for its feature's scale and diverges from a static ridge. Against filterpy's `KalmanFilter`, matching explicit `q`, fixed `obs_var` with `p0`, and per-coefficient `coef_half_life` agree to `1.1e-15` relative error (and no-intercept standardized fits to `1.0e-14`). Setting `share_p=True` leaves predictions identical whenever all targets are present on every row (except under explicit `q`), matching per-target `P` bit for bit on section 4 of [VALIDATION.md](../VALIDATION.md).

### `huber` — robust regression

*API:* [`rheon.spec.huber`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber) — *Rust:* [`robust.rs`](../../crates/rheon-core/src/robust.rs) — *Outputs:* [fields](../OUTPUTS.md#huber)

Exponentially weighted Huber regression on running sums that down-weights rows with large residuals.

| property | specification |
|---|---|
| **Use when** | Heavy target outliers or fat tails pull ordinary least squares off course; use [`quantile`](#quantile--robust-regression) for conditional percentiles or [`sgd`](#sgd--stochastic-gradient-descent) (`loss="huber"`) for $O(k)$ steps. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`, `support_coef`, optional `huber_scale_<t>` (`emit_huber_scale=True`). |
| **Cost & state** | $O(k^2)$ per-target weighted Gram update + scheduled solve; $O(k^2)$ per target (+ temporary refit buffer). |
| **Decay & window** | `half_life` decays per-target sums and MAD/RMS scale (or `huber_scale_half_life`); refuses `window_size`. |
| **Warm-up & gates** | Omitted default `min_weight` equals unknowns (`k + fit_intercept`) checked against each target's Kish size (explicit `min_weight` reads raw weight); one-time exact refit of the first rows, by default once their leverages settle the fit (within `max_state_bytes`), or at `huber_refit_rows`; `ill_conditioned` withholds nearly dependent features as [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) does, and exact duplicates are fitted as one. |

Use `huber` instead of [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when heavy outliers would pull ordinary least squares off course. Use [`quantile`](#quantile--robust-regression) for conditional medians or tail quantiles, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="huber"` when `O(k)` per-row updates are required instead of `O(k²)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber), and output fields in [OUTPUTS.md](../OUTPUTS.md#huber). Unlike `ewridge`, `huber` accepts `ridge=` as a single scalar only (never a list). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `e` be the out-of-sample residual against the pre-row fit, `δ` be `huber_delta`, and `σ` be the pre-row residual scale. By default, `σ` is the MAD (exponentially weighted median of `|e|` divided by `Φ⁻¹(3/4) = 0.6745`). Each row enters [`ewridge`'s](#ewridge--exponentially-weighted-ridge-regression) running sums `S_j`, `η_j`, and `W_j` with its weight reduced by its residual, and `β_j` solves on `ewridge`'s schedule:

```math
\begin{aligned}
w_r &= w \cdot \min\!\left(1,\; \frac{\delta \sigma}{\lvert e \rvert}\right) && \text{(Huber weight; } w \text{ until } \sigma > 0\text{)} \\
S_j, \eta_j, W_j &: \text{ same update as } \texttt{ewridge} \text{ with } w_r \text{ in place of } w \\
\texttt{ridge\_scale="mean":}\quad &(S_j + P)\,\beta_j = \eta_j && (P = \mathop{\mathrm{diag}}\nolimits(0, p_1, \dots, p_k)) \\
\texttt{ridge\_scale="sum":}\quad &(W_j S_j + p \cdot \text{ridge} \cdot I)\,\beta_j = W_j \eta_j && (W_j \text{ after Huber weights; intercept penalized})
\end{aligned}
```

Symbols `z`, `w`, `S_j`, and `η_j` match the [notation table](../MODELS.md#models), `W_j` is the Huber-weighted sum behind `S_j` and `η_j`, and `p` is the cumulative decay product. As in [`ewridge`](#ewridge--exponentially-weighted-ridge-regression), omitting `ridge` under `standardize=False` and `ridge_scale="mean"` uses variance-relative penalties $`p_i = \texttt{ridge\_factor} \cdot c_{ii}`$ (default `ridge_factor=1e-6`), dropping zero-variance columns cleanly.

Because robust weights differ per target, `huber` maintains separate running sums per target rather than sharing one Gram across targets. The `norm` parameter switches from Huber's monotone weight (`"huber"`) to any of four redescending M-estimator norms matching `statsmodels.robust.norms`: `"tukey"` (biweight, default `huber_delta=4.685`), `"andrews"` (wave, `1.339`), `"hampel"` (three-part, `2.0`), or `"ramsay"` (exponential, `0.3`). While `weight_sum` always reports raw decayed weights `w`, omitting `min_weight` gates the default floor (`k + fit_intercept`) against each target's Kish effective size so uniform weight rescaling does not shift readiness. Passing an explicit `min_weight` compares against raw decayed weight. Once a target reaches `huber_refit_rows` learned rows, those initial rows are refit once to convergence and online learning continues from that solution. See *The refit of the first rows* and *The scale* in the docstring's Notes for full details.

#### Example

**Outliers pull ordinary least squares far off slope, whereas default `huber` and `quantile` stay near truth.** Here roughly 2% of rows jump by +50 whenever `x > 0`, tilting the slope upward. Using non-robust RMS scaling (`huber_scale="rms"`) lets far more pull leak through:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2x + noise with ~2% of rows corrupted by +50 where x > 0.
rng = np.random.default_rng(5)
n = 10_000
x = rng.standard_normal(n)
y = 1.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
wild = (rng.random(n) < 0.04) & (x > 0)
y[wild] += 50.0
pl.DataFrame({"x": x, "y": y}).write_parquet("wild.parquet")

# Compare least squares, MAD-scaled Huber, RMS-scaled Huber, and median regression.
common = dict(targets=["y"], features=["x"], half_life=float("inf"))
specs = [
    rp.spec.ewridge("ewridge", **common),
    rp.spec.huber("huber", **common),                         # defaults: huber_delta=1.345, huber_scale="mad"
    rp.spec.huber("huber_rms", huber_scale="rms", **common),  # non-robust RMS residual scale
    rp.spec.quantile("median", quantile=0.5, **common),
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("wild.parquet"))
# Print each model's fitted slope alongside the true slope of 2.
print(f"wild rows: {wild.sum()} of {n}; the true slope: 2")
for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
    print(f"{r['spec']}: slope {r['coef']:.2f}")
```

```text
wild rows: 218 of 10000; the true slope: 2
ewridge: slope 2.89
huber: slope 2.02
huber_rms: slope 2.18
median: slope 2.03
```

`huber` still assigns small nonzero weights to extreme outliers, landing close to truth (`2.02`). Median regression (`quantile=0.5`) reads only the residual sign beyond its narrow band ([`quantile`](#quantile--robust-regression)), bounding any outlier's pull to that of an ordinary row (`2.03`). Because outliers inflate the root mean square itself, `huber_rms` widens its threshold and drifts to `2.18`.

#### See also

Related models and guides:

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least-squares fit on identical running sums.
- [`quantile`](#quantile--robust-regression): conditional quantile regression sharing the same sums, MAD scale, and refit mechanism.
- [`sgd`](#sgd--stochastic-gradient-descent) with `loss="huber"`: `O(k)` per-row Huber steps.
- [`rls`](#rls--recursive-least-squares): reproduced within `1e-9` by `huber` with `ridge_scale="sum"`, `huber_delta=inf`, `solve_every=0`, and `ridge` equal to `rls`'s `delta`, at weights all equal.
- [Run algorithm H over one Gram](../how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram): exact offline Huber regression from a shared Gram in two passes per iteration.
- [Bound a run's memory](../how-to/bound-memory.md#bound-the-rows-a-refit-holds): capping cross-group refit memory via `refit_budget`.
- [Reproduce an earlier version's fit](../how-to/reproduce-an-earlier-versions-fit.md): disabling the initial refit with `huber_refit_rows=0`.

#### Notes

See [The robust scale and the refit of the first rows](../explanation/robust-scale.md) for why residual scaling must be robust, 40-seed refit benchmarks, and the trade-off during abrupt level shifts.

**If a feature can hold a wild value, set `outlier_threshold=5`.** The Huber weight bounds a far target and not a far feature that the target does not follow. On 40 simulated streams with noise of standard deviation 1, one feature value a million standard deviations out left the median distance from the true line at 1.00, and at 0.03 with the option. Where the target did follow the value, the two were alike. See [Wild values and `outlier_threshold`](../explanation/outlier-threshold.md).

**Initial refit sizing and iteration cap.** By default, `huber` buffers opening rows up to `max_state_bytes` (`256 KiB` default, `8 (k + 26)` bytes per row under the MAD) and tries IRLS at `max(2k, 16)` rows and each doubling. It commits once row leverages settle (`<= 1/16`, Kish count `>= 16` per degree of freedom) and the split-half chi-square agreement test passes. When `max_state_bytes` holds fewer than two rows per coefficient (from 116 features at the default cap), the default leaves the refit off and warns; an explicit `huber_refit_rows` works at any width up to `2^20` rows. Once committed, subsequent per-row throughput stays within `2%` of normal speed. Passing a count smaller than the number of coefficients (such as `200` rows at `1,000` features) leaves the problem ridge-dominated and hits the `200`-pass iteration cap (~`9 s` once, logged in `solve_failures`). Although a `50`-pass cap would take ~`2 s` there, `200` passes is needed for heavy one-sided contamination. Across `3,000` streams (`50`–`500` rows, up to `45%` one-sided shifts), `50` passes hit the cap on `127` streams for `huber` versus `8` at `200` passes (slowest: `428` passes). For `sgd(loss="huber")`, those counts were `149` and `9` (all nine above `39%` contamination).

**Reference parity.** One-pass `huber` matches a NumPy reference of its exact recursion within `1e-12` of `1 + |pred|` (max observed `1.9e-15`), and its initial refit matches statsmodels' `RLM` within `1e-5`. With `huber_delta=inf`, `ridge_scale="sum"`, and solving every row, it matches `rls` (`delta=ridge`) within `1e-9` at weights all equal. Against a full-stream offline objective such as scikit-learn's `HuberRegressor`, online `huber` lands close rather than exact for two structural reasons:

| reason | applies to |
|---|---|
| each row's Huber weight is computed from the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted median (exact over buffered residuals before refit, sketch-estimated afterward or without refit) rather than the offline median of final residuals | every row (or root mean square under `"rms"`) |

### `quantile` — robust regression

*API:* [`rheon.spec.quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile) — *Rust:* [`robust.rs`](../../crates/rheon-core/src/robust.rs) — *Outputs:* [fields](../OUTPUTS.md#quantile)

Exponentially weighted quantile regression targeting the conditional `quantile` level of each target.

| property | specification |
|---|---|
| **Use when** | You need a conditional median or tail percentile (`quantile=tau`) unaffected by outlier magnitude; use [`expectile`](#expectile--expectile-regression) for distance-weighted tails. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`, `support_coef`. |
| **Cost & state** | $O(k^2)$ per-target Newton step + scheduled solve; $O(k^2)$ per target (+ temporary refit buffer). |
| **Decay & window** | `half_life` decays per-target sums and centered MAD scale; refuses `window_size`. |
| **Warm-up & gates** | Omitted default `min_weight` equals unknowns (`k + fit_intercept`) checked against each target's Kish size (explicit `min_weight` reads raw weight); withholds `not_identified` until about two rows a coefficient by Kish's size of the decayed weights, and takes least-squares rows, served at the level of their residuals, until the rows carry a band (more of them at a tail level); one-time exact refit at `quantile_refit_rows` (default 500 up to 100 features); `ill_conditioned` withholds nearly dependent features as [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) does, and exact duplicates are fitted as one. |

Use `quantile` for a conditional median immune to extreme targets, or for conditional tails such as the `0.9` quantile of returns where a conditional mean misses tail behavior. Use [`huber`](#huber--robust-regression) for a robust mean, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"` when `O(k)` per-row updates are required instead of `O(k²)`.

Two kinds of data need a setting that is not the default: a target that [mostly repeats one value](#a-target-that-mostly-repeats-one-value) beside a feature of a few values, and a feature with [a value far out](#a-feature-value-far-out).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile), and output fields in [OUTPUTS.md](../OUTPUTS.md#quantile). `quantile` accepts a scalar `ridge=` (refusing lists) and refuses `feature_sets` because out-of-band rows step through one per-target system. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`quantile` takes one out-of-sample Newton step per row on the check loss smoothed over a uniform kernel of half-width `h`, linearized around the pre-row fit. Let `e` be the residual, `τ` be `quantile`, and `σ` be the target's centered MAD residual scale (`Q_0.5(|e - Q_0.5(e)|)` divided by `Φ⁻¹(3/4) = 0.6745`, giving shift invariance at tail quantiles and a 50% breakdown point). `w_h` is the band's half-width in units of `σ` and `τ_h` the level the smoothed equation is run at (both below). Let `A` be the factorized in-band system and `u` be the deviation from band feature means. Symbols `z`, `w`, `S_j`, and `η_j` follow the [notation table](../MODELS.md#models):

```math
\begin{aligned}
\psi(e) &= \tau_h - \mathbf{1}\{e < 0\}, \qquad h = \sigma \cdot w_h && \text{(band half-width)} \\
\lvert e \rvert < h: &\quad \text{least-squares update to } S_j, \eta_j \text{ at weight } \frac{w}{2 w_h} \text{ with target } y + 2 h \bigl(\tau_h - \tfrac{1}{2}\bigr) \\
\lvert e \rvert \ge h: &\quad S_j \text{ unchanged; add } w \cdot \sigma\, \psi(e)\, z \text{ into } \eta_j \text{ over band weight, capped at } \frac{\lvert e' \rvert}{1 + u^\top A^{-1} u}
\end{aligned}
```

Dividing both sides of the smoothed Newton equation by `2 w_h` keeps every row at unit weight `w` in the objective even as `w_h` shrinks with `n`, while preserving exact target-scale and weight-scale equivariance. The leverage cap ensures no row moves its own prediction past its target. The rows between two solves are all scored at the same fit, and the solve takes the sum of their steps. So `e'` is the part of `e` that the rows since the last solve have left, read at the fit the sums already solve to: it is 0 once that fit is past the row's target. It is read where the row's step, repeated over the weight learned since the solve, would pass the target, and is `e` itself elsewhere. After a feature's lasting shift every row lies the same way out. Capped at `e` one by one, `m` such rows would multiply the fit's error there by `1 - m` at each solve. A feature that has had one value in the band has no curvature there to step against. So a row outside the band that moves it enters $S_j$ instead, as a least-squares row at target `y` and weight $w \sigma \lvert \psi(e) \rvert / \lvert e \rvert$. Its pull is the step's, its curvature is its own, and the target is solved on it at once. As in [`ewridge`](#ewridge--exponentially-weighted-ridge-regression), omitting `ridge` under `standardize=False` uses variance-relative penalties `ridge_factor * c_ii` (default `1e-6 * c_ii`), and columns without usable spread inside the smoothing band are dropped from the solve (coefficient `0`) rather than divided by tiny `ridge`. During the initial exact refit, if a smoothing band holds an active feature constant, the refit falls back to a majorizer pass. Omitting `min_weight` checks the default floor (`k + fit_intercept`) against each target's Kish effective sample size, while an explicit `min_weight` checks raw decayed weight. Under `emit_robust_se`, penalized quantile bread matrices preserve target-scale equivariance without double-dividing by band width and residual density.

**The band is as wide as the rows in hand call for.** Let `k` be the coefficient count, the intercept included, `n` the target's decayed Kish size `(Σ v)² / Σ v²`, `Φ` and `φ` the standard normal's distribution and density, and `q = Φ⁻¹(τ)`:

```math
\begin{aligned}
w_h &= \max\bigl(\text{quantile\_eps},\; \min(1, w_n),\; w_\text{need}\bigr) \\
w_n &= \left(\frac{3k}{q_e^2\, \varphi(q_e)\, n}\right)^{1/3}, \quad q_e = \max(\lvert q \rvert, \sqrt 2) \\
w_\text{need} &: \; n \bigl(\Phi(c + w) - \Phi(c - w)\bigr) = \text{the rows a fit needs, about } 2k
\end{aligned}
```

`w_n` is the width with the least squared error of a typical prediction under normal noise (Kaplan and Sun 2017). `w_need` keeps enough rows inside the band to determine its Hessian. It governs at a tail level under a short half-life, where few targets lie near the quantile. At `τ = 0.99`, 11 coefficients and a half-life of 70 rows, a band as wide as the scale would hold 10 rows by Kish's size, and 22 are needed. Smoothing moves the solution, because the density is not flat over the band: `c(w)` above is the residual quantile the smoothed equation at `τ` would settle on. The equation is therefore run at `τ_h`, the mean of `Φ` over `[q − w_h, q + w_h]`, whose solution under normal noise is the `τ`-quantile. `τ_h` tends to `τ` as the band narrows, so the fit's limit does not depend on the noise being normal. `quantile_eps` defaults to a numerical floor of `1e-6`.

**Where no such band exists, a row enters as an ordinary least-squares row.** That is until the decayed count of rows reaches about `2k`, while `σ = 0`, and whenever the band holds less than one row a coefficient. It is also while the band that would hold enough rows shifts the fit by more than two of its standard errors, `|c(w_need) − q| > 2 √(k τ(1 − τ)/n) / φ(q)`. At 11 coefficients the last ends at 22 rows by Kish's size at the median, 30 at the 0.9 level and 186 at 0.99. Kish's size levels off near `2.9 · half_life` for rows one unit apart, so there a half-life under about 16, 16 and 65 rows keeps every row a least-squares row for good.

**The prediction adds the level that the rows' residuals say the fit is off by.** An exact quantile fit has a share `τ` of its own rows at or below it, whatever its slopes: that is the condition its intercept solves. A least-squares fit is of the mean and does not meet it, and a smoothed one meets it only nearly. While the refit's rows are held, the residuals are those of every held row at the fit as it now stands, `r_i = y_i − z_i'β`, with decayed weights `v_i`:

```math
\begin{aligned}
\hat y &= z^\top \beta + \alpha\, \frac{Q_\tau}{1 - k/n}, \qquad \alpha = \max\!\left(0,\; 1 - \frac{\tau (1 - \tau)}{n\, d^2}\right), \qquad d = F(0) - \tau \\
Q_\tau &= \text{the mean of the weighted } u\text{-quantile of } r \text{ over } u \in [\tau - c, \tau + c], \qquad c = \min\bigl(\tfrac{1}{2n}, \tau, 1 - \tau\bigr)
\end{aligned}
```

The window `[τ − c, τ + c]` is one row's worth of weight wide. At equal weights that is the quantile that places each residual at the midpoint of its weight and joins them by lines. At uneven ones a residual counts by its weight in the window, so an outlier whose weight has decayed to nothing sets no level however far out it is. `F(0)` is the share of the weight under 0. Each residual is spread evenly to either side of itself, by half the mean distance of the nearest `1/n` of the weight at other values. A step of the fit may leave a row at 0 to rounding, and counted whole it would change sides on that rounding. At equal weights this spreads the residual nearest 0 half way to its nearer neighbor and moves no other. So `d` is how far the share of rows below the fit is from `τ`, and `τ(1 − τ)/n` is its variance at a fit on its level. So `α` is near 1 where the residuals say the fit is off its level, as after least-squares rows at a tail. It is 0 where they are within a standard error of it, as at the median of symmetric noise. One rule covers both kinds of row, so nothing jumps where one gives way to the other. `1 − k/n` is what a fit of `k` coefficients shrinks the residuals of its own rows by; up to `n = k + 1` there is no level.

**Once no row is held, a residual moves with the fit.** The rows are gone by then and each residual `e` was scored by an earlier fit. `ω` counts what the fit has moved by since, at the features' decayed means `x̄`, and the level is read about it, whole:

```math
\begin{aligned}
\omega &\leftarrow \omega + (\beta_0' - \beta_0) + (\beta' - \beta)^\top \bar x \quad \text{at each solve}, \qquad \text{keep } e + \omega \\
\hat y &= z^\top \beta + Q_\tau - \omega
\end{aligned}
```

with `Q` of the values kept. `α` is left out because these are errors on rows the fit had not seen, so what they say of its level is what the next row will find. Shrunk, a fit on a short memory would stay part of the way to its level on every row, always on the mean's side. There is no level while `ω` is itself within half a row of the `τ`-quantile. Without `ω`, a fit that has moved to a new level would still be served the distance its old residuals say it is off by, and count the move twice. The values are in a signed sketch of fixed size, within 2.2% of a residual's distance from the fit. The refit starts it from the held rows' residuals at the refitted coefficients. Reading held rows costs a pass over them for every prediction, so while they are held (at most 500, or 10 a coefficient) a row costs several times what a later one does.

**A row past the fit's reach counts for less in the level.** A row far out in the features misses its prediction by the slopes' error there, which says nothing of the level. With `s` the row's share of the weight learned and `Var(x_i)` the feature's variance in the rows the coefficients are read from, `x̄` and the residuals kept take a row of weight `w` at the weight `v`:

```math
d^2 = \sum_i \frac{(x_i - \bar x_i)^2}{\mathop{\mathrm{Var}}\nolimits(x_i)}, \qquad v = w \min\!\left(1,\; \frac{1}{s\, d^2}\right)
```

`s·d²` is the row's leverage, the variance of the fit's own error there over the noise's. Up to 1 the residual is mostly noise, and the row counts whole: after 2,500 rows with no half-life, that is out to 50 deviations in one feature. Past it the residual is mostly the slopes' error, and the row counts at the weight where the two are equal. So one value at a million deviations moves nothing the level is read from, and neither does a run of them, until the fit has a row of the run in its band and with it the feature's new spread. A feature that has been constant so far has no variance: a row off the constant is not counted at all until the fit has one.

**Residuals that no longer say where the targets are are let go.** `ω` corrects a residual for what the fit has moved by at `x̄`. It does not say why the fit moved. After a jump of the target the old rows lie to one side of the new ones, and with no half-life they would never be forgotten. What shows it is the prediction served. While its level is right, the next target is under it with the chance `p₀ = (τm + ½)/(m + 1)`, that of a quantile read of `m` rows, whatever the noise. The quantile at the mirrored level `1 − τ` of the same rows has the same chance on its far side. So a target falls beyond the one, beyond the other or between them with the chances `q`, `q` and `1 − 2q`, where `q = min(p₀, 1 − p₀)`. The rows are bet against those chances. With `p` the chance of the cell a target fell in, and `h` of the `c` rows since the bet began in that cell:

```math
f = \frac{h + p}{(c + 1)\,p}
\qquad W \leftarrow \max\bigl(1,\; W (1 + u\,(f - 1))^{1/D}\bigr)
```

Near the median, where the middle cell would hold less than one row, there are two cells, under the prediction and over it.

Three cells see a jump soonest. Two see a slow drift sooner. The first target in a cell that none of `c` rows fell in costs a bet the factor `1/(c + 1)`, and away from the median two of the three cells are rare where one of the two is. So two bets run side by side, one on the cells and one on the side of the prediction alone, and `W` is the mean of the two.

`u = v / max(v_top, v)` is the row's weight `v` over the heaviest one kept. The stake has to be in proportion to `v`: the level is the quantile of the rows at those weights, so where some kinds of row fall under it more often than others, only stakes in the same proportion balance out. While the level is right the bet then gains nothing in expectation, whatever the fit misses in the features. For rows whose sides do not depend on the rows before them, `W` passes `n/0.05` at most once in twenty times the `n` rows the fit holds, however often it is looked at (Ville's inequality). Once it does, all the residuals kept are aged until together they weigh what the rows since the bet began do. The new rows then count for as much as the old ones, and a level let go by mistake is not left to the next row alone. After a jump the bet is won again until the old rows are few. At the median the prediction is back within one noise deviation about 30 to 40 rows after a jump of 20. At `τ = 0.9` it takes 8 or 9 rows after a rise and 55 to 75 after a drop. A drop takes longer because it puts every target on the side nine in ten were on already, and it is the mirrored quantile that shows it.

**Targets that arrive late count for as much as they say.** Rows predicted before the first of them was learned are all off by whatever happened in between, so they fall on one side together even where the level is right. Counted one by one, each such run would win the bet. `D` is how many of them say what a single row would. A block is the rows predicted before the block's first target was known. With `z = u (1{under} − ĉ)`, `ĉ` the share of rows that fell under the prediction in the blocks before:

```math
D = \max\Bigl(1,\; 1 + \frac{\sum_{\text{blocks}} \bigl[(\sum z)^2 - \sum z^2\bigr]}{\sum_{\text{rows}} u^2\, p_0 (1 - p_0)}\Bigr)
```

This is the design effect of a cluster sample. It is 1 where each target is known before the next row is predicted, and where late rows have nothing in common. On a week of rows learned 35 minutes late, whose noise comes in bursts that ten rows at a time share and that fade within minutes, the check loss at `τ = 0.905` is 5.6% over the true quantile's. Counting each row as one made it 11.1%. The price is that among such noise a level that does move is followed later.

**Noise that stays alike for longer than its targets take to arrive still moves the level.** To the bet it looks like a level that keeps moving, and the level follows it. Take noise that keeps 0.8 of its last value, with targets that arrive at once. The next row is predicted slightly better than by a fit without the bet (check loss 0.1% to 1.9% lower), from 1.2 to 5.5 times as far from the long-run quantile.

Where a residual is close to the fit, the level moves by some tens of times what the fit does, and carries the rounding of the data that much further. On a target near `1e9`, whose doubles are `1.2e-7` apart, a prediction may be off by about `2e-5`. Where a kept residual sits within that rounding of a bucket's edge it is counted in the next one: in 10 of 400 streams that moved predictions for some tens of rows by more, at worst by `1.6e-3`, 0.025 of a standard error. With features near `1e9` it is typically off by under `1e-6`, and by about `1e-4` for some rows while the level crosses a jump. Subtract a level that large first if the last digits matter.

**Measured, the share of targets at or under the prediction is near the one asked from the first predictions on.** Each cell is that share, then the check loss over the true quantile's, on 200 streams of 10 features with Student-t(4) noise:

| `quantile` | `half_life` | rows 30 to 100 | rows 100 to 400 | rows 1,000 to 3,000 |
|---|---|---|---|---|
| 0.5 | 10 | 0.500 / 1.28 | 0.499 / 1.26 | 0.500 / 1.26 |
| 0.5 | none | 0.499 / 1.18 | 0.499 / 1.04 | 0.500 / 1.00 |
| 0.9 | 10 | 0.903 / 1.25 | 0.902 / 1.24 | 0.887 / 1.23 |
| 0.9 | 100 | 0.881 / 1.20 | 0.874 / 1.05 | 0.899 / 1.04 |
| 0.9 | none | 0.883 / 1.20 | 0.886 / 1.05 | 0.900 / 1.01 |
| 0.99 | 10 | 0.988 / 1.22 | 0.990 / 1.18 | 0.976 / 1.26 |
| 0.99 | 100 | 0.982 / 1.21 | 0.988 / 1.08 | 0.989 / 1.05 |
| 0.99 | none | 0.982 / 1.21 | 0.988 / 1.06 | 0.989 / 1.03 |

At a half-life of 10 rows every row here is a least-squares row, and the level alone places the prediction.

**Under a short half-life a tail quantile covers slightly less than it is asked for, for good.** The fit and its level are read from few rows, and the error of both puts some targets over a line that is right for the rows it was read from. From row 4,000 of 20,000, on three streams a cell of normal, Student-t(4) and exponential noise at 3 and 10 features, the share at or under `quantile=0.9` was:

| `half_life` | 20 | 50 | 100 | 200 | 1,000 |
|---|---|---|---|---|---|
| share at or under | 0.893 to 0.895 | 0.897 to 0.898 | 0.898 to 0.899 | 0.899 to 0.900 | 0.900 to 0.901 |

At `quantile=0.98` it was 0.972 to 0.980 up to a half-life of 200, and at 0.5 within 0.002 of the level. A longer half-life brings it closer, and where the share itself must hold, as for an interval, [`conformal`](../how-to/put-an-interval-on-a-prediction.md) corrects for the errors it sees.

**With no half-life the slopes weigh every row alike, and the level is read from the rows since the last jump.** The slopes are those of the check loss on every row in memory, whatever regime it came from. The level follows the rows as they are now. Take a drop of 20 noise deviations at row 2,000, at `quantile=0.9`. Over 100 streams the prediction is first back within one of the new level after about 75 rows with no half-life and 55 at a half-life of 100 rows, and at the median after about 40 and 30. The fit itself moves later, once enough new rows are in memory. While it does, the prediction is off by up to 0.7 on average: from row 1,000 to 3,000 after the jump at a half-life of 1,000 rows, and for thousands more with none. An exact fit of the same rows, `statsmodels.QuantReg`'s, stays above every new target until the old rows are under a tenth of the weight. So `coef`'s intercept after a change is not `QuantReg`'s on all rows. Give a stream whose slopes change a half-life, which they follow. `weight_sum` counts the rows the slopes are fitted on, not the fewer the level may be read from.

The level is one number for every row, so it gives the asked share of targets on average over rows that are alike and leaves the shape of the fit alone. Under noise whose spread varies with the features, a least-squares fit's lines at two values of `quantile` are parallel, where a fit on enough rows for a band spreads them: coverage is then right on average and wrong at each end of the feature. Few rows cannot place an extreme level either: past `1 − 1/(2n)` the level nears the largest residual held.

`pred` is null with `not_identified` until Kish's size reaches about `2k` rows; under a half-life below about `0.71 k` rows it stays null, and a [`ReadinessWarning`](../explanation/warm-up-and-readiness.md) says so. Under very unequal weights one heavy row takes Kish's size down, so single rows turn null in the middle of a stream. `coef`'s intercept includes the level, so the last `coef` applied to a row is its prediction, and it moves with each new residual, between two solves too. With `fit_intercept=False` there is no intercept to hold it: `pred` includes it and `coef` does not. What the fit learns never includes it.

#### Example

**`quantile=0.9` recovers the conditional 90% quantile line.** With unit-variance normal noise around `1 + 2x`, the true 0.9 quantile is `1 + 1.28 + 2x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2x + N(0, 1); its true 0.9 quantile is 2.28 + 2x.
rng = np.random.default_rng(4)
x = rng.standard_normal(20_000)
y = 1.0 + 2.0 * x + rng.standard_normal(20_000)
pl.DataFrame({"x": x, "y": y}).write_parquet("tail.parquet")

q90 = rp.spec.quantile(
    "q90", targets=["y"], features=["x"], half_life=float("inf"),
    quantile=0.9,                                  # target conditional quantile level
)
bank = rp.ModelBank([q90])
bank.fit(pl.scan_parquet("tail.parquet"))          # learn all rows without materializing output
# Compare fitted coefficients against the true 0.9 quantile line.
print("the true line: intercept 2.28, slope 2.00")
c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"found: intercept {c['intercept']:.2f}, slope {c['x']:.2f}")
```

```text
the true line: intercept 2.28, slope 2.00
found: intercept 2.29, slope 1.98
```

Beyond its narrow band, median regression reads only the sign of each residual, so outliers exert no extra pull. In [`huber`'s example](#huber--robust-regression), `quantile(quantile=0.5)` estimates slope `2.03` against a true `2` where `ewridge` is pulled to `2.89`.

#### A target that mostly repeats one value

**If your target mostly repeats one value and a feature takes few values, fit each value of that feature apart.** Name the feature in `group` and leave it out of `features`. With both in one fit, the model can lose the rows of one value of the feature, and predict them as if they had another. In this simulated example the fee is 5 for a standard order and 8 for an express one, and 5% of the orders pay a surcharge:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 6,000 orders. The fee is 5 for a standard order and 8 for an express one, plus a surcharge on 5%.
rng = np.random.default_rng(14)
n = 6_000
express = (rng.random(n) < 0.3).astype(int)
distance = rng.standard_normal(n)
surcharge = np.where(rng.random(n) < 0.95, 0.0, rng.exponential(3.0, n))
pl.DataFrame(
    {"express": express, "distance": distance, "fee": 5.0 + 3.0 * express + surcharge}
).write_parquet("orders.parquet")

# The same quantile with the flag as a feature, and with one fit for each value of the flag.
common = dict(targets=["fee"], quantile=0.25, half_life=float("inf"))
specs = [
    rp.spec.quantile("together", features=["distance", "express"], coef_every=1, **common),
    rp.spec.quantile("apart", features=["distance"], group="express", **common),
]
out = pl.scan_parquet("orders.parquet").rheon.fit_predict(specs).collect()

# How far the usual prediction is from the fee in each group, over the last 3,000 orders.
off = out.tail(3_000).group_by("express").agg(
    pl.col(name).struct.field("resid_fee").abs().median().alias(name)
    for name in ["together", "apart"]
)
for r in off.sort("express").iter_rows(named=True):
    print(f"express={r['express']}: off by {r['together']:.0f} together, {r['apart']:.0f} apart")

# The share of the flag's coefficient that comes from the rows, and not from the ridge.
support = out["together"].struct.field("support_coef")[-1]   # intercept, distance, express
print(f"support of the flag: {support[2]:.2f}")
```

```text
express=0: off by 0 together, 0 apart
express=1: off by 3 together, 0 apart
support of the flag: 0.00
```

The fit `together` predicts the express orders at the standard fee, 3 too low. Once most residuals are 0, the band of rows that set the slopes is almost zero wide. It then holds the rows of one fee alone, where the flag hardly varies, so the ridge outweighs the rows and holds the flag's coefficient near 0.

**To see whether a fit has lost a group, read two things.** The first is [`support_coef`](../explanation/warm-up-and-readiness.md#identification-a-report-with-no-gate), the share of each coefficient that comes from the rows. The second is the usual size of `resid_<t>` at each value of the feature. The figures here are for 1,800 fits of simulated data: 200 streams of 3,000 rows, each at the levels 0.25, 0.5 and 0.75 with half-lives of 100 rows, 1,000 rows and none. A flag is on for 30% of the rows, one more feature is normal, and 95% of the targets lie exactly on a line that the flag moves by 1. A fit counts as lost where its check loss over the last 1,000 rows is more than 50% above the true line's.

| sign | 649 lost fits | 1,151 others |
|---|---|---|
| `support_coef` of the flag under 0.5 at the last row | 640 | 7 |
| median absolute residual of one group over 0.05, over the last 1,000 rows | 609 | 0 |

The bank also gives one [`ReadinessWarning`](../explanation/warm-up-and-readiness.md) when a `support_coef` is under 0.5. It says that predictions are unaffected where the column duplicates another or is constant. A flag that the target depends on is neither, and its rows are predicted wrongly.

**Grouped by the flag, 2 of the 1,800 fits were lost instead of 649.** Of the 649, 648 were at the levels 0.25 and 0.5 and one at 0.75. Which fits are lost can turn on the last digits of the data, so a fit that is right on one sample says little about the next.

**The cost is that each group learns every slope from its own rows.** On 800 simulated fits where nothing was lost, with a count of mean 1.5 as the feature, the mean check loss was 1.45% above the true line's when grouped by the count and 0.06% in one fit. So group by a feature of few values that each have plenty of rows. Grouping by several flags at once, and groups of few rows, were not measured. `quantile` takes at least one feature, so this is for a flag beside others.

**Do not set `ridge=0` or `ridge_factor=1e-12` instead.** They left 12 and 255 of the 1,800 fits lost, but the ridge is also what bounds the coefficients where the features of the rows in the band are nearly dependent. On 2,632 fits of real trades and one-minute prices, 21 fits under `ridge=0` and 8 under `ridge_factor=1e-12` ended with over 1,000 times the check loss of the default ridge. In one, the intercept reached 7e11 on a target whose values are mostly 0.

#### A feature value far out

**If a feature can hold a wild value, set `outlier_threshold=5`.** The model bounds what a far target does to the fit, and not what a far feature does. One value a million standard deviations out takes that feature's slope to near 0 for thousands of rows. On 40 simulated streams with noise of standard deviation 1, one such value at row 2,000 left the median distance from the true line at 1.00 over rows 2,050 to 4,000, and at 0.04 with the option. It was the same whether the target followed the far value or not. On the same streams without the far value, every prediction was the same to the last digit with the option and without it. [Wild values and `outlier_threshold`](../explanation/outlier-threshold.md) covers what it costs on other data, such as a skewed feature.

#### See also

Related models:

- [`huber`](#huber--robust-regression): robust conditional mean regression using unsigned MAD scale.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): ordinary least squares on identical running sums.
- [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"`: `O(k)` per-row quantile gradient steps.

#### Notes

See [The refit of the first rows](../explanation/robust-scale.md#the-refit-of-the-first-rows) for 50-stream benchmarks comparing `quantile`'s refit against statsmodels' `QuantReg`. Refit buffer sizing, default row count, and `refit_budget` behave identically to [`huber`](#huber--robust-regression).

**Reference parity.** One-pass `quantile` matches a NumPy reference of its recursion within `1e-9` of `1 + |pred|`. Against full-stream offline `QuantReg`, online `quantile` lands close rather than exact for three reasons:

| reason | applies to |
|---|---|
| each row is linearized around the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted centered MAD (exact before refit, signed-sketch-estimated afterward or without refit) rather than the offline scale of final residuals | every row |
| the check loss is kernel-smoothed across the shrinking band `[-h, h]` | every row (the band narrows as `n^(-1/3)` unless an explicit `quantile_eps` floor is set) |

See *Why a Newton step* and *The scale* in the docstring's Notes for skewed-noise comparisons against `QuantReg` and MAD versus RMS scaling.

### `expectile` — expectile regression

*API:* [`rheon.spec.expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) — *Rust:* [`expectile.rs`](../../crates/rheon-core/src/expectile.rs) — *Outputs:* [fields](../OUTPUTS.md#expectile)

Asymmetric least-squares expectile regression that weights positive residuals by `tau` and non-positive residuals by `1 - tau`.

| property | specification |
|---|---|
| **Use when** | A conditional tail level (`expectile=tau`) should weight tail observations by squared distance past the cut; use [`quantile`](#quantile--robust-regression) for rank-based tails. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`. |
| **Cost & state** | $O(k^3)$ per-row Cholesky solve per target (or exact IRLS over window rows), or $O(k^2)$ per row between solves under `solve_every`; $O(k^2)$ state (+ optional window ring). |
| **Decay & window** | `half_life` decays asymmetric sums; supports exact `window_rows` and `window_size` (checked against `max_state_bytes`). |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); adaptive initial exact refit when `tau != 0.5`; `ill_conditioned` withholds nearly dependent features, under a window or during the refit only where the target needs their difference, and exact duplicates are fitted as one. |

Use `expectile` when a conditional tail summary should reflect *how far* observations fall into the tail rather than only their count—for instance, the `0.9` expectile of losses, latency, or demand. At `expectile=0.5`, the objective equals ordinary least squares. Use [`quantile`](#quantile--robust-regression) when you want a rank-based tail that extreme values cannot pull.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile), and output fields in [OUTPUTS.md](../OUTPUTS.md#expectile). Because each expectile level assigns different asymmetric weights to every row, two levels share no running sums, so each spec fits one level. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `a(r)` equal `tau` when `r > 0` and `1 - tau` when `r ≤ 0`, with `x`, `y`, `w`, and `λ` as in the [notation table](../MODELS.md#models). Per target, `expectile` stores asymmetrically weighted `m`, `C`, `ȳ`, `c`, and total weight `S` beside raw-weighted `W`, feature means `μ`, and feature variances `s`:

```math
\begin{aligned}
\text{pred} &= \beta_0 + x^\top \beta_s, & r &= y - \text{pred} && \text{(before the update)} \\
a &= a(r) \;\bigl(\text{or } \tfrac{1}{2} \text{ before the first fit}\bigr) \\
S &= \lambda S + w a, & f &= \frac{w a}{S}, & W &= \lambda W + w, & g &= \frac{w}{W} \\
d &= x - m, & e &= y - \bar{y}, & m &\leftarrow m + f d, & \bar{y} &\leftarrow \bar{y} + f e \\
C &\leftarrow (1 - f)(C + f\, d d^\top), & c &\leftarrow (1 - f)(c + f\, d e) \\
s &\leftarrow (1 - g)\bigl(s + g (x - \mu)^2\bigr), & \mu &\leftarrow \mu + g(x - \mu) \\
\beta_s &= \left(C + \text{ridge} \cdot \frac{W}{S} \mathop{\mathrm{diag}}\nolimits(s)\right)^{-1} c, & \beta_0 &= \bar{y} - m^\top \beta_s
\end{aligned}
```

`ridge` scales each slope penalty by `W` times that feature's variance while sparing the intercept, acting as `ridge` pseudo-rows in every feature's own units so `x`, `1000·x`, and `x + 10⁴` yield identical predictions. That is the default `standardize=True`. Setting `standardize=False` puts `ridge·W` on every slope in raw squared units. Feature spread `s` uses raw weights regardless of residual sign, matching the exact refit so online learning stays aligned immediately afterward. The default `ridge=1e-6` makes every solve well-defined from row one. Setting `ridge=0` targets the exact unpenalized loss and waits for one row per coefficient. Centered moments preserve numerical accuracy even when feature means dwarf their spreads.

Because one row's step cannot flip its own residual sign, one solve per row suffices—except that online sums cannot retroactively flip earlier rows' signs after coefficients shift. Each target therefore runs a one-time exact refit on its initial rows and rebuilds its running sums with those exact sign assignments. By default (when `refit_rows`, `refit_span`, and windows are unset), the buffer doubles from `max(16, 2 k)` rows up to the remaining share of `max_state_bytes` without a hard feature-count cutoff. It commits once the exact refit satisfies `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32`). Both checks use asymmetric weights `w a` so tail levels wait for enough heavy-side rows. It commits early if decayed weight from the previous check has fallen to at most `7.5%`, or upon reaching the byte cap. Intermediate checks install their exact refit while waiting. At `expectile = 0.5`, one-pass sums are already exact least squares, so the default refit stays off. Each group reserves `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults). Setting `refit_rows` fixes an exact count, while `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the clock (enforcing `max_state_bytes` as rows arrive). Passing `window_rows` or `window_size` instead refits all rows inside the active window exactly on every solve (every row by default), iterating weighted least squares (with step halving if loss rises) until no residual sign changes.

**Solving on a schedule.** `expectile` solves on every row by default. `solve_every` and `max_rows_between_solves` space the solves as `ewridge`'s do: between solves each row updates the sums in $O(k^2)$ and is predicted, and judged above or below the fit, at the last solve's coefficients. At 20 features and `expectile=0.9`, a solve every 25 clock units took 283 ns a row against 1,814 ns solving on every row (Apple M4 Pro, two threads).

#### Example

**`expectile=0.9` tracks the upper asymmetric tail pulled by right-skewed noise.** Unit-mean exponential noise has a `0.9` expectile near `2.03`, putting the true line around `1 + 2.03 + 0.5x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 0.5x + Exp(1); its true 0.9 expectile is ~3.03 + 0.5x.
rng = np.random.default_rng(7)
x = rng.standard_normal(20_000)
y = 1.0 + 0.5 * x + rng.exponential(1.0, 20_000)
pl.DataFrame({"x": x, "y": y}).write_parquet("skewed.parquet")

# Fit the 0.9 expectile across the entire stream.
upper = rp.spec.expectile(
    "upper", targets=["y"], features=["x"], half_life=float("inf"),
    expectile=0.9,                                 # asymmetric tail level
)
bank = rp.ModelBank([upper])
bank.fit(pl.scan_parquet("skewed.parquet"))        # learn all rows without materializing output
# Inspect the recovered intercept and slope.
c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
print(f"found: intercept {c['intercept']:.2f}, slope {c['x']:.2f}")
```

```text
found: intercept 3.03, slope 0.51
```

#### See also

Related models:

- [`quantile`](#quantile--robust-regression): rank-based conditional quantile insensitive to extreme values.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): exact least squares (equivalent to `expectile=0.5`) with full diagnostics.
- [`huber`](#huber--robust-regression): outlier-resistant conditional mean.

#### Notes

**Reference parity.** `expectile` implements the same objective as statsmodels' `RLM` with `MQuantileNorm(tau, LeastSquares())`: the initial refit matches it to `2.3e-14` relative error, and exact hard-window fits match to `7.6e-15`. An intercept-only window matches `scipy.stats.expectile` within `2` ulps of the largest target. At `tau = 0.5`, the one-pass step is exact decayed least squares to rounding. At asymmetric levels (`tau ≠ 0.5`), one-pass steps are a streaming approximation. Across 10 seeds with decay, fitted values averaged `0.02` to `0.4` full-sample sampling standard errors from exact decayed expectiles (worst case `1.2` at `500` rows, `tau = 0.9`). Without decay, the initial refit shrank that discrepancy fivefold at `500` rows.

**State bounds.** Running sums store `k(k+1)/2 + 2k + 4` numbers per target for `k` coefficients. Fixed refit buffers store `refit_rows · (features + 2)` numbers per target until refit, and `window_rows` stores `8 (features + targets + 1) + targets` bytes per row. Both validate upfront against `max_state_bytes` (`256 KB` default, at most `max_total_bytes`). Clock windows (`window_size`) check `max_state_bytes` dynamically as rows arrive, issuing one warning per group at half capacity and refusing the chunk at the cap with the group name and byte count.

**Zero-weight rows.** Rows with weight `0` receive predictions without entering any clock step, window, or `weight_sum`. The next positive-weight row decays directly from the previous counted row.

### `sgd` — stochastic gradient descent

*API:* [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) — *Rust:* [`sgd.rs`](../../crates/rheon-core/src/sgd.rs) — *Outputs:* [fields](../OUTPUTS.md#sgd)

Online stochastic gradient descent taking one gradient step per row across six loss functions.

| property | specification |
|---|---|
| **Use when** | Wide feature sets require $O(k)$ per-row updates across squared, Huber, quantile, epsilon-insensitive, Poisson, or logistic losses; use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact $O(k^2)$ fits. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`. |
| **Cost & state** | $O(k)$ per-row gradient step ($O(k \log k)$ with simplex bounds); $O(k)$ state per target. |
| **Decay & window** | `half_life` decays `weight_sum`, scaler, loss scales, and AdaGrad sums, and sets the default `inv_scaling` rate `1/(1 + λW/w̄)` when neither `schedule` nor `learning_rate` is given (coefficients themselves do not shrink on gaps); refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); automatic per-row step cap guards overshoot. |

Use `sgd` when per-row learning must stay `O(k)` for `k` features without solving linear systems. With `loss="poisson"`, it fits count targets in `O(k)` per row (compared to `O(k³)` Newton steps in [`glm`](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie)), and it supports slope bounds and sum constraints (`coef_min`, `coef_max`, `coef_sum`) for problems like portfolio weights. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact `O(k²)` ridge regression, [`huber`](#huber--robust-regression) or [`quantile`](#quantile--robust-regression) for moment-based robust or quantile regression, and [`pa`](#pa--passive-aggressive-regression) when you want closed-form steps with no learning rate.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd), and output fields in [OUTPUTS.md](../OUTPUTS.md#sgd). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `p` be the pre-row prediction, `h` the inverse link, `d` the loss derivative with respect to `eta`, `lrᵢ` the step size for coefficient `i`, and `Gᵢ` AdaGrad's decayed sum of squared gradients. Each unweighted per-unit loss gradient (and slope `l2` term) is clipped to `clip = clip_gradient · u` before multiplying by the row's weight over the weights' own size, `w / w̄` (below), so uniform weight rescaling does not distort clipping. Under `standardize=False` (`z = [1, x]` in raw caller units), each row takes:

```math
\begin{aligned}
\eta &= z^\top \beta, \qquad p = h(\eta), \qquad d = \frac{\partial L}{\partial \eta} \\
\bar w &= \frac{\sum_r \lambda^{a_r} w_r}{\sum_r \lambda^{a_r}} \qquad \text{(the rows that carried the target, this row in)} \\
g_0 &= \mathop{\mathrm{clamp}}\nolimits(d,\, \pm \text{clip}) \cdot \frac{w}{\bar w}, \qquad g_i = \mathop{\mathrm{clamp}}\nolimits(d \cdot z_i,\, \pm \text{clip}) \cdot \frac{w}{\bar w} + \mathop{\mathrm{clamp}}\nolimits(l_2 \beta_i,\, \pm \text{clip}) && \text{(no } l_2 \text{ on intercept)} \\
\beta_i &\leftarrow \beta_i - \text{lr}_i g_i, \qquad \text{lr}_i = \begin{cases}
\text{learning\_rate}, & \texttt{schedule="constant"} \\
\text{learning\_rate} / (1 + \lambda W / \bar w)^{\text{power}}, & \texttt{schedule="inv\_scaling"} \\
\text{learning\_rate} / (\sqrt{G_i} + 10^{-8} u), & \texttt{schedule="adagrad"} \\
1 / (\alpha (t_0 + t)), & \texttt{schedule="optimal"}\; (\alpha = l_1 + l_2 > 0)
\end{cases}
\end{aligned}
```

With `l1 > 0`, `sgd` applies Tsuruoka et al.'s cumulative L1 penalty alongside `l2` (matching scikit-learn's `SGDRegressor(penalty="l1"/"elasticnet")`). With `invariant=True` (squared loss on non-AdaGrad schedules), each row takes Karampatziakis and Langford's importance-weight-invariant step `−expm1(−lr·(w/w̄)·‖z‖²) / ‖z‖²`. With `average=True`, predictions use a decay-weighted Polyak-Ruppert running average of the live iterates.

Because `λ·W` is the pre-row weight decayed to the current clock and `Gᵢ` decays by `λ` identically, an intervening zero-weight row leaves subsequent learning rates unchanged. Under a finite `half_life` (or `lam < 1`), omitting both `schedule` and `learning_rate` selects `schedule="inv_scaling"`, `power=1.0`, `learning_rate=1.0`. Its step gain `(w/w̄) / (1 + λW/w̄) = w / (w̄ + λW)` is the running mean's `1 / t` at weights all equal, whatever their size, and approaches `1 − λ`, matching the stream's half-life under `loss="squared"`. The step is not divided by the loss's curvature (`p(1 − p)` under `logistic`, the rate under `poisson`), so under those two losses the fit's memory is not the half-life. Use [`glm`](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) for them under a half-life.

`w̄` is the weights' own size: the rows' mean weight, each row counted by its decay since (`λ^a`). A row's weight is read over it wherever the step reads the weight: the gradient, the inverse-scaling rate, the step cap and the intercept's running-mean comparison below. So `learning_rate`, `l1` and `l2` mean the same, and the fit is the same, at weights times any constant: weights in grams or in kilograms fit alike. `w̄` is `c` at weights all `c` and exactly 1 at weights of 0 and 1. The first row is the stream's own size whatever its weight, and a row far heavier than the rest makes the rest light beside it until it fades. Without decay (`half_life=inf`), omitting them keeps `schedule="constant"` with `learning_rate=0.01`. Setting `learning_rate` explicitly without `schedule` keeps `schedule="constant"`, and setting `schedule="inv_scaling"` explicitly keeps `learning_rate=0.01` and `power=0.5`. On strongly correlated features under a long half-life, first-order convergence along weak eigenvectors scales as `1 / ((1 − λ)·λ_min)`. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when features are strongly correlated.

The unit factor `u` makes gradient clipping and AdaGrad's epsilon scale-invariant. Under `squared` and `huber` losses (whose gradients share target units), `u` equals the target spread `s_y`, and clipping waits until `s_y` is defined. Under the other four losses (whose gradients are signs, counts, or probability errors), `u = 1`.

Each loss determines its link, inverse link `h`, and derivative `dL/d eta`:

| loss | link | `p = h(eta)` | `dL/d eta` |
|---|---|---|---|
| `squared` | identity | `eta` | `p − y` |
| `huber` | identity | `eta` | `clamp(p − y, ±delta·s)` |
| `quantile` | identity | `eta` | `1{y < p} − τ` |
| `epsilon_insensitive` | identity | `eta` | 0 within `eps·s_y` of `y`, else `sign(p − y)` |
| `poisson` | log, for count targets | `exp(clamp(eta, ±30))` | `p − y` |
| `logistic` | logit, for 0/1 targets | `sigmoid(eta)` | `p − clamp(y, 0, 1)` |

Here `delta` is `huber_delta`, `τ` is `quantile`, `eps` is the insensitive tube half-width, and `s_y` is the target's exponentially weighted standard deviation. Residual scale `s` defaults to out-of-sample MAD `|y − p| / 0.6745` (`huber_scale="mad"`, or RMS under `"rms"`).

Under the default `standardize=True`, steps operate on standardized features `z̃ᵢ = (xᵢ − mᵢ)/sᵢ` (or uncentered `z̃ᵢ = xᵢ/sᵢ` using root mean square `sᵢ` without an intercept). The unweighted loss gradient `d·z̃ᵢ` and ridge term `l2·sᵢ·βᵢ` are clipped separately before multiplying by `w`, giving `gᵢ = clamp(d·z̃ᵢ, ±clip)·w + clamp(l2·sᵢ·βᵢ, ±clip)`. Once standardization warms up, each step maps directly into raw caller coordinates:

```math
\beta_i \leftarrow \beta_i - \frac{\text{lr}_i g_i}{s_i}, \qquad \beta_0 \leftarrow \beta_0 - \text{lr}_0 g_0 + \sum_i \frac{m_i\, \text{lr}_i g_i}{s_i}
```

For identity-link losses with an intercept, early rows step the intercept to a mean of the rows so far instead of taking a raw gradient step. Letting `W_y` be the target's cumulative undecayed learned weight (including the current row), `a = w/W_y`, and `n` be Kish's effective count (the rate's gain on the intercept is `lr·w/w̄`, so `a > rate` reads `lr·W_y/w̄ < 1`):

```math
\begin{aligned}
\texttt{squared},\; \texttt{huber}: &\quad \beta_0 \leftarrow \beta_0 - a \cdot d && \text{(while } a > \text{rate or } n \le 22\text{; under \texttt{adagrad}, only } n \le 22\text{)} \\
\texttt{quantile},\; \texttt{epsilon\_insensitive}: &\quad \beta_0 \leftarrow \beta_0 + H(e_1, \dots, e_t) && \text{(while } n \le 22\text{)}
\end{aligned}
```

`H` is the mean of the rows learned so far under Hampel's weights at `start_outlier_threshold`, each row read as `e_i`, its target less the slopes' part of its prediction, as an offset from the intercept. See *Target level initialization* in the docstring's Notes for the formula.

#### Example

**Fit count targets with `loss="poisson"` and adaptive per-coordinate rates (`schedule="adagrad"`).** The log link guarantees positive predicted rates for true log-rate `0.5 + 0.3·x0 − 0.2·x1`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate Poisson counts with log-rate 0.5 + 0.3*x0 - 0.2*x1.
rng = np.random.default_rng(6)
n = 50_000
x0, x1 = rng.standard_normal((2, n))
y = rng.poisson(np.exp(0.5 + 0.3 * x0 - 0.2 * x1)).astype(float)
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("counts.parquet")

# Fit Poisson SGD with AdaGrad per-coordinate step sizes.
counts = rp.spec.sgd(
    "counts", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
    loss="poisson",                          # negative targets fail with an error naming the row
    schedule="adagrad", learning_rate=0.05,  # adaptive per-coefficient step sizes
)
bank = rp.ModelBank([counts])
bank.fit(pl.scan_parquet("counts.parquet"))
print("truth:  {'intercept': 0.5, 'x0': 0.3, 'x1': -0.2}")
print("fitted:", {r["term"]: round(r["coef"], 2) for r in bank.coef().iter_rows(named=True)})
```

```text
truth:  {'intercept': 0.5, 'x0': 0.3, 'x1': -0.2}
fitted: {'intercept': 0.51, 'x0': 0.31, 'x1': -0.21}
```

Every fitted coefficient lands within `0.01` of the generating log-rate.

**Choose `start_outlier_threshold` on your own data.** One stream has one start, which says little. So cut the data into many short streams, one a group, and fit the candidates side by side. This target is right-skewed and its feature hardly moves it, where a 0.9 quantile loses most from a robust start:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# 300 short streams of a right-skewed target that the feature hardly moves.
rng = np.random.default_rng(9)
n, streams = 1_000, 300
x = rng.standard_normal(n * streams)
y = 0.1 * x + rng.lognormal(size=n * streams)
pl.DataFrame({
    "stream": np.tile(np.arange(streams), n), "row": np.repeat(np.arange(n), streams), "x": x, "y": y,
}).write_parquet("streams.parquet")

# The same 0.9 quantile from three starts, one spec each.
starts = {"start_2": 2.0, "start_4": 4.0, "start_mean": float("inf")}
bank = rp.ModelBank([
    rp.spec.sgd(
        name, targets=["y"], features=["x"], group="stream", half_life=float("inf"),
        loss="quantile", quantile=0.9, start_outlier_threshold=cut,
    )
    for name, cut in starts.items()
])
frame = pl.read_parquet("streams.parquet")
learned = bank.fit_predict(frame).filter(frame["row"] >= 50)

# The mean pinball loss of each start over rows 50 to 999 of every stream.
for name in starts:
    r = learned[name].struct.field("resid_y")
    print(f"{name:10s} {(r * (0.9 - (r < 0))).mean():.4f}")
```

```text
start_2    0.5659
start_4    0.5531
start_mean 0.5410
```

The lowest loss wins if the first rows hold no wild target. Here 4 halves what the default loses, and still leaves a wild target out. At `quantile=0.5` the order reverses, and the default wins.

#### See also

Related models and tuning guides:

- [`pa`](#pa--passive-aggressive-regression): closed-form steps with no learning rate, sharing the same scaler and slope bounds.
- [`huber`](#huber--robust-regression) and [`quantile`](#quantile--robust-regression): moment-based robust and quantile fits.
- [`ftrl`](#ftrl--online-logistic-regression): sparse logistic or linear steps with exact L1 zeroing.
- [Choose a learning rate](../how-to/choose-a-learning-rate.md#choose-sgds-learning-rate): setting effective memory via learning rates.
- [Follow a level that moves](../how-to/follow-a-level-that-moves.md#give-sgds-huber-scale-a-shorter-memory): shortening `huber_scale_half_life` when levels shift.
- [Fit a count target](../how-to/fit-a-count-target.md): configuring `loss="poisson"` and `clip_gradient`.
- [Bound the coefficients](../how-to/bound-the-coefficients.md#bound-the-slopes-of-sgd): enforcing `coef_min`, `coef_max`, and `coef_sum`.

#### Notes

**Automatic per-row step-size cap prevents single-row overshoot.** A gradient step multiplies the row's residual by `1 − q`, where `q = lr·(w·c·|z|² + l2)` and `c` is the loss curvature. Crossing `q = 1` overshoots the target, and crossing `2` moves farther from it than before. Whenever `q > 1`, `sgd` caps that row's rate to `1 / (w·c·|z|² + l2)` (normalized least mean squares) while leaving all other rows the same to the bit. Constant rates past the uncapped stability threshold (`0.261` across five standardized features) now converge cleanly instead of diverging. The cap guards single-row spikes identically. When a feature sat constant for `3,000` rows before jumping to `z = 35.5` at half-life `1,000`, uncapped SGD spiked its slope to `11.8` (true slope `1`), while the cap held it within `1.21`. Legacy saved states predating this cap continue using their original check, emitting `unstable_rate` while gains exceed the stability bound. See *The step's cap* in the docstring's Notes.

**Quantile and epsilon-insensitive fits leave far targets out of their start.** Their steps are at most the learning rate, so the intercept needs a start near the target's level, and a wild target must not set it. Until about 23 rows of equal weight are learned, the intercept is a mean of those rows under Hampel's weights. Rows within `start_outlier_threshold` (default 2) robust standard deviations of their median count in full, and rows past four times that not at all. With one target `1e6` off among them, their plain mean left the intercept about `43,000` off for good. Up to 11 wild rows of the 23 now leave it in place. A group keeps those rows, at most 24 pairs of numbers a target, until the learning rate takes over the intercept. A group that ends sooner keeps them for good.

**A quantile in the long tail of a skewed target starts more slowly for it.** About 23 rows cannot tell a long tail from a few wild values, so this start lies nearer the bulk of the rows than their mean does. A quantile in the long tail starts farther off, and the other quantiles nearer. The long tail is the upper one of a right-skewed or mostly zero target, and the lower one of a left-skewed target. The table gives the excess pinball loss at row 1,000 against the plain mean's, which `inf` is, over 2,000 streams a row. The fits have five to eight features, no half-life and the default rate:

| target | quantile | `2` | `4` | `8` |
|---|---|---|---|---|
| counts of doctor visits (statsmodels' `randhie`) | 0.9 | +29% | +15% | +6% |
| the same | 0.5 | −54% | −39% | −23% |
| the same | 0.1 | −44% | −27% | −15% |
| 60% zeros, the rest lognormal | 0.9 | +25% | +12% | +4% |
| ages of abalone (LIBSVM's copy) | 0.9 | +5% | +1% | 0% |
| the same | 0.1 | −5% | −1% | 0% |
| lognormal, mirrored (left-skewed) | 0.1 | +12% | +5% | +1% |
| lognormal | 0.9 | +5% | +2% | 0% |
| normal | 0.1, 0.5, 0.9 | 0% | 0% | 0% |

The cost fades as the rate brings the intercept in. Under `schedule="inv_scaling"`, which is nearer converged at row 1,000, the normal streams' tail quantiles do lose about 1%. On the doctor visits' 0.9 quantile it is 47% at row 100 and 22% at row 2,000. What a higher setting gives up is protection from targets that are off by a few standard deviations. Here is the median's excess loss at row 1,000 on the normal streams, as a multiple of a clean stream's from the mean:

| among the first 23 targets | `2` | `4` | `8` | `inf` |
|---|---|---|---|---|
| three off by 5 standard deviations | 1.24 | 1.71 | 1.92 | 1.93 |
| one off by 20 | 1.01 | 1.01 | 1.22 | 2.61 |
| one off by `1e6` | 1.01 | 1.01 | 1.01 | 330,000 |
| eleven off by `1e6` | 1.14 | 1.14 | 1.14 | 3,600,000 |

Keep 2 for a median, for a target of no marked skew, or where the first rows are not to be trusted. Try 4 to 8 for a quantile in the long tail of a skewed target. Set `inf` only where no wild target can come among the first rows. The second example above compares them on data of your own.

**A far target is held to a bound in the epsilon-insensitive tube.** Nothing is learned from a residual inside the tube, which is `eps` of the target's standard deviation `s_y` wide, so one target `1e6` off used to stop the fit: without a half-life, for good. A row's squared distance from the target's mean now counts for at most what all the rows before it add up to, or the square of `eps_outlier_threshold` standard deviations where that is more. At the default of 4.8 the bound is 5 standard deviations out on the 25th row and moves farther with each row, up to 38 at a half-life of 1,000 rows. At 16 rows or less it stands at 4.8. The default is the square root of 23.2, the rows at which a normal variance is known to a relative error of 0.3. A nearer bound would hold ordinary rows too, since a short memory is only a few rows. On streams with no far targets the error stays within 1.5%, and rises by at most 0.5%, at half-lives from 1 row to 100.

The first 23 or so rows are too few to judge by. They are kept, at most 24 pairs of numbers a target, and read again from their median outward once there are enough. Under a half-life of 8 rows or less, or at very uneven weights, there never are, and they are read again once 24 are kept. That is the limit of what is stored, not a sign that the spread is known.

A far target among those rows has a cost until they are read again, on about the 25th row. The tube stands wide until then and the slopes hardly move. With one target `1e6` off on the fifth row, `sgd`'s error over rows 25 to 100 is about twice that of the same stream without it at a half-life of 30 rows, 1.3 times at 5 and 1.1 times with none. From row 150 it is within 5% with a half-life, and still 1.1 times without one. `pa` catches up sooner: 1.1 times over rows 25 to 100 at a half-life of 30, and level from row 50. A group that ends before its 25th row gets only `sgd`'s start, which sets the intercept right, and not the bound.

This covers a number of far targets and not a rate of them. Without decay the fit still learns after 6 at `eps=0.1` and has stopped by 14. Where the noise is strongly skewed, 10 leave it with five to eight times the error. With a half-life of 16 rows or more they are absorbed where they come more than one half-life apart. Under 16 rows they must come farther apart: the fit is close to a clean stream's from about 16 rows apart at a half-life of 10, 12 at 5, 10 at 3 and 6 just above 1. At 12, 10, 8 and 4 rows apart it is nearly as far off as with no bound. Where they keep coming, set [`outlier_threshold`](../explanation/outlier-threshold.md).

Four targets are not covered:

- One that has held a single value so far. Its spread is 0, so the first row to differ is believed whole, and a far one stops the fit until the decay forgets it.
- A far row that weighs as much as all the rows before it, as after a long gap, or a row of weight 60 among rows of 1 at a half-life of 5. By itself the tube believes it whole, and stands wide until the rows after it outweigh it. At a half-life of 1 row or less that is every row, at equal weights. On a clock of float stamps as large as epoch seconds, rounding can put a half-life of exactly one step on either side of that.
- One that mostly repeats a value, on about 71% of its rows where they come at random. A bound would take its spread toward 0, and the tube with it. So while the rows that exactly repeat the row before them have more than half the decayed weight, no row is held, and a far one widens the tube. A feed that stands still does this to any target. About one half-life of exact repeats turns the bound off (11 rows at a half-life of 10, 99 at 100), until almost a half-life after they end. Without decay it takes more repeats than all the rows before. Under very uneven weights one heavy row off the value can outweigh the repeats and bring the bound back. The error was then about 1.1 times what it is with no bound at `eps=1`, 1.007 for `pa` and up to 1.03 for `sgd` at `eps=0.1`, and 1.001 at the default.
- One that stays near a value and never repeats it exactly, such as zeros with a small jitter. It is held, so its tube falls toward 0 and every row teaches, as at `eps=0`. The error was up to 1.8 times what it is with no bound at `eps=1`, 1.5 times at `eps=0.1` and 1.08 times at the default. The last two were largest with 99% or more of the rows near the value and a half-life of 100 rows or more, or none. Rounding helps only at a step of about three times the jitter or more, where most rows do repeat.

**A target that rests near one value needs a higher `eps_outlier_threshold`.** The setting is the least distance the bound may stand at, in the target's running standard deviations. A farther bound keeps that target's spread, and a far target then widens the tube for longer. The table's first figure is the spread of such a target over its plain standard deviation, the median over 6 streams of 4,000 rows. The second is the rows for which one target `1e6` off leaves the tube of a clean stream over twice as wide:

| half-life, share near the value | 4.8 | 10 | 30 | 100 | `inf` |
|---|---|---|---|---|---|
| 10 rows, 95% | 0.05, 0 | 0.67, 8 | 1, 44 | 1, 76 | 1, 341 |
| 30 rows, 98% | 0.06, 0 | 0.20, 0 | 1, 92 | 1, 188 | 1, 981 |

At a half-life of 100 rows with 99.5% near the value it takes 100, which costs 444 rows, where 30 keeps 0.48 of the spread and costs 121. Values from 4.0 to 6.3 behave alike. `inf` holds no target, and one far target then stops the fit for as long as it is remembered. `pa` takes the same setting.

**Default standardization keeps one learning rate usable across heterogeneous feature scales.** Without it, features 100× wider push the default learning rate past its stability ceiling and throttle every step to normalized LMS speed. Once every feature's variance reaches relative standard error `0.3` (row `24` at earliest, later for heavy-tailed features), coefficients stay in raw caller units so ongoing scaler movement does not shift predictions. At `half_life=10` (true slope `2`), storing coefficients in moving standardized coordinates drifted the slope to `3.03` (R² `0.978`), whereas storing them in caller units held it at `2.02`.

**Huber refit, quantile convergence, and squared-loss parity.** Initial refitting brings `sgd(loss="huber")` close to statsmodels' `RLM`. See [The refit of the first rows](../explanation/robust-scale.md#the-refit-of-the-first-rows) for 40-seed comparisons alongside `huber`. Under `loss="quantile"` with `schedule="inv_scaling"`, 100,000 rows of skewed noise land within `0.022` (median) and `0.027` (`0.9` quantile) of `QuantReg` (where least squares sits `0.3` and `1.3` away). Under squared loss with `standardize` and no intercept, `sgd` finishes within `0.05` of NumPy least squares over `20,000` rows, and reported coefficients reproduce predictions to `1e-13`.

### `pa` — passive-aggressive regression

*API:* [`rheon.spec.pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) — *Rust:* [`pa.rs`](../../crates/rheon-core/src/pa.rs) — *Outputs:* [fields](../OUTPUTS.md#pa)

Passive-aggressive regression taking the smallest coefficient step needed to pull each row inside an error margin.

| property | specification |
|---|---|
| **Use when** | You want $O(k)$ margin-based regression steps with no learning rate to tune; use [`sgd`](#sgd--stochastic-gradient-descent) for non-margin losses or explicit step schedules. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`. |
| **Cost & state** | $O(k)$ closed-form projection step per row; $O(k)$ state per target. |
| **Decay & window** | `half_life` decays `weight_sum`, feature scaler, and margin spread `s_y` (coefficients stay intact); refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); `mode` (`"pa"`, `"pa1"`, `"pa2"`) bounds noise steps. |

Use `pa` for `O(k)` per-row updates without tuning a learning rate. Use [`sgd`](#sgd--stochastic-gradient-descent) when you need other losses or an explicit learning-rate schedule, and [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact moment-based ridge regression.

**On a noisy target, set `average=True`.** The plain iterate steps toward each row outside the margin, noise included, while the average smooths those steps and follows a change more slowly. `half_life` does not fade the coefficients: it ages `weight_sum`, the feature scaler, `s_y` and that average. Under `"pa1"`, `c` is in the target's units, so rescale it with the target.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa), and output fields in [OUTPUTS.md](../OUTPUTS.md#pa). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each row requires the fit to land within `eps·s_y` of `y`, where `s_y` is the target's exponentially weighted standard deviation (matching `sgd`'s epsilon-insensitive tube, and like it holding a far target to [doubling the sum of squares](#sgd--stochastic-gradient-descent)). Letting `p` be the prediction and `z = [1, x]` under `standardize=False`, the update follows the chosen `mode`:

```math
\begin{aligned}
\text{loss} &= \max\!\bigl(0,\; \lvert y - p \rvert - \text{eps} \cdot s_y\bigr), \qquad q = \lVert z \rVert^2 \\
\tau &= \begin{cases}
\text{loss} / q, & \texttt{mode="pa"} \\
\min(c,\; \text{loss} / q), & \texttt{mode="pa1"} \\
\text{loss} / (q + 1 / (2 c)), & \texttt{mode="pa2"}
\end{cases} \\
u &= \frac{\sum \lambda^{a} w}{\sum \lambda^{a}} \\
\beta &\leftarrow \beta + \min(w / u, 1) \cdot \tau \cdot \mathop{\mathrm{sign}}\nolimits(y - p) \cdot z
\end{aligned}
```

`u` is the weights' own size: the rows' mean weight, each row counted by its decay since (`λ^a`), over the rows that carried the target, the current row in. It is 1 at weights of 0 and 1, so a row of that size takes its whole step, a lighter one the share `w / u`, and a heavier one counts as one of it; weights times any constant give the same fit.

Under the default `standardize=True`, `sgd`'s scaler forms standardized vector `z̃` in place of `z`. After scaler warm-up, coefficients remain in caller units and each step maps back using the row's running means `mᵢ` and standard deviations `sᵢ`:

```math
\begin{aligned}
\text{step} &= \min(w / u, 1) \cdot \tau \cdot \mathop{\mathrm{sign}}\nolimits(y - p) \\
\beta_i &\leftarrow \beta_i + \frac{\text{step} \cdot \tilde{z}_i}{s_i}, \qquad \beta_0 \leftarrow \beta_0 + \text{step} - \sum_i \frac{m_i \cdot \text{step} \cdot \tilde{z}_i}{s_i}
\end{aligned}
```

See *The margin's scale*, *c and the target's units*, and *The margin* in the docstring's Notes for scaling details. Setting `average=True` predicts from a decay-weighted Polyak-Ruppert running average of the iterates.

#### Example

**Enforce slope caps (`coef_max`) in `pa` just as in `sgd`.** Here the true model is `1 + 2·x0 − x1`, and setting `coef_max=1.5` holds `x0`'s slope below `1.5` while the remaining coefficients adjust:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate y = 1 + 2*x0 - x1 + noise.
rng = np.random.default_rng(7)
n = 20_000
x0, x1 = rng.standard_normal((2, n))
y = 1.0 + 2.0 * x0 - 1.0 * x1 + 0.3 * rng.standard_normal(n)
pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("pa.parquet")

# Compare unconstrained PA against PA with slopes capped at 1.5.
common = dict(targets=["y"], features=["x0", "x1"], half_life=float("inf"), c=0.1)
specs = [
    rp.spec.pa("free", **common),
    rp.spec.pa("capped", coef_max=1.5, **common),   # cap every slope at 1.5
]
bank = rp.ModelBank(specs)
bank.fit(pl.scan_parquet("pa.parquet"))
# Print final fitted coefficients for both specs.
for name in ("free", "capped"):
    fitted = {r["term"]: round(r["coef"], 2) for r in bank.coef().filter(pl.col("spec") == name).iter_rows(named=True)}
    print(f"{name}: {fitted}")
```

```text
free: {'intercept': 0.99, 'x0': 2.02, 'x1': -0.98}
capped: {'intercept': 0.89, 'x0': 1.48, 'x1': -1.09}
```

The unconstrained fit recovers truth within `0.02`. Capping `x0` below `1.5` shifts the intercept to `0.89` and `x1`'s slope to `−1.09` to compensate.

#### See also

Related models and tuning guides:

- [`sgd`](#sgd--stochastic-gradient-descent): gradient steps across multiple losses sharing the same scaler and slope bounds.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): exact moment-based ridge regression.
- [Follow a level that moves](../how-to/follow-a-level-that-moves.md): increasing `c` or differencing targets when levels drift.
- [Choose a learning rate](../how-to/choose-a-learning-rate.md#choose-pas-mode): selecting a capped or damped `mode` for streams with outliers.
- [Bound the coefficients](../how-to/bound-the-coefficients.md#bound-the-slopes-of-pa-with-a-small-c): choosing a small `c` when combining `pa` with `coef_min`, `coef_max`, or `coef_sum`.

#### Notes

**Reference parity.** With `eps=0`, no intercept, raw features, and unit weights, `pa` matches river's `PARegressor` across all three modes to `2e-15` in predictions and `9e-16` in coefficients over `500` rows. Comparison uses `eps=0` because river measures its margin in raw target units whereas `pa` measures it in units of `s_y`.

### `ftrl` — online logistic regression

*API:* [`rheon.spec.ftrl`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl) — *Rust:* [`ftrl.rs`](../../crates/rheon-core/src/ftrl.rs) — *Outputs:* [fields](../OUTPUTS.md#ftrl)

Online logistic regression (or sparse linear regression) using Follow-The-Regularized-Leader Proximal updates.

| property | specification |
|---|---|
| **Use when** | You fit sparse $0/1$ logistic or high-dimensional linear streams in $O(k)$ per row with exact L1 zeroing; use [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for mean-scale penalties. |
| **Inputs & outputs** | `targets`, `features` → `pred_<t>`, `resid_<t>`, `coef`. |
| **Cost & state** | $O(k)$ per-row coordinate update; $O(k)$ per-coordinate running sums per target. |
| **Decay & window** | `half_life` decays per-coordinate sums `zz`, `d` (seeded at `beta/alpha`), and `n` (by `λ²`), using predictable Fisher information under decayed logistic; `l1` and `l2` act on slopes only (defaults `standardize=True`, `l2=0.0`, decayed logistic `max_step=1.0`); refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); `strict_binary=True` refuses targets outside `{0, 1}`. |

Use `ftrl` for `0/1` targets or high-dimensional sparse regression updated in `O(k)` per row. FTRL-Proximal (McMahan et al. 2013) drives weak coefficients to exact zero via `l1` while adapting per-feature step sizes to gradient history. Use [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for a mean-scale L1 penalty that stays invariant to sample size, and [`sgd`](#sgd--stochastic-gradient-descent) for other loss functions.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl), and output fields in [OUTPUTS.md](../OUTPUTS.md#ftrl). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `β` be the working coefficient vector, `zz`, `n`, and `d` be per-coordinate sums (with `d` seeded at `beta / alpha` under decay), and `λ_t` be the decay since the target's previous learned row (equal to `λ` when every row has a positive-weight target). Parameters `alpha`, `beta`, `l1`, and `l2` control step rate and slope regularization (`l1` and `l2` leave the intercept unpenalized at every half-life, and `l2` defaults to `0.0`):

```math
\begin{aligned}
\beta_0 &= -\dfrac{zz_0}{r_0}, \qquad r_i = \begin{cases} d_i, & \text{finite } \texttt{half\_life} \\ (\beta + \sqrt{n_i}) / \alpha, & \texttt{half\_life=inf} \end{cases} \\
\beta_i &= \begin{cases}
0, & \lvert zz_i \rvert \le l_1 \\
-\dfrac{zz_i - \mathop{\mathrm{sign}}\nolimits(zz_i)\, l_1}{r_i + l_2}, & \lvert zz_i \rvert > l_1
\end{cases} \qquad \text{(slopes)} \\
p &= \mathop{\mathrm{sigmoid}}\nolimits\!\bigl(\mathop{\mathrm{clamp}}\nolimits(z^\top \beta,\, \pm 30)\bigr) \qquad \bigl(\text{or } m_y + s_y (z^\top \beta) \text{ under } \texttt{loss="squared"} \text{ with } \texttt{standardize=True}\bigr) \\
zz_i &\leftarrow \lambda_t zz_i, \qquad n_i \leftarrow \lambda_t^2 n_i, \qquad d_i \leftarrow \lambda_t d_i \qquad \text{(on each learned row)} \\
\bar w &= \frac{\sum_r \lambda^{a_r} w_r}{\sum_r \lambda^{a_r}} \qquad \text{(the rows that taught the target, this row in)} \\
g_i &= (p - y)\, z_i\, w / \bar w \qquad \bigl(\text{divided by } s_y \text{ under } \texttt{loss="squared"} \text{ with } \texttt{standardize=True}\bigr) \\
v_i &= \begin{cases} p(1 - p)(z_i w / \bar w)^2, & \texttt{loss="logistic"} \text{ with finite } \texttt{half\_life} \\ g_i^2, & \text{otherwise} \end{cases}, \qquad s_i = \frac{\sqrt{n_i + v_i} - \sqrt{n_i}}{\alpha} \\
g_i &\leftarrow \mathop{\mathrm{clamp}}\nolimits\!\bigl(g_i,\; \pm \texttt{max\_step} \cdot (r'_i + l_{2,i})\bigr) \qquad \text{(when } \texttt{max\_step} \text{ is finite; } l_{2,0} = 0\text{)} \\
zz_i &\leftarrow zz_i + g_i - s_i \beta_i, \qquad n_i \leftarrow n_i + v_i, \qquad d_i \leftarrow d_i + s_i
\end{aligned}
```

**Row weights.** `w̄` is the weights' own size: the rows' mean weight, each row counted by its decay since. Read over it, a row's weight makes `alpha`, `beta`, `l1` and `l2` worth the same number of rows, and the fit the same, at weights times any constant. Read in its own units, weights times `1e-3` made the proximal prior and penalties a thousand times the rows' worth. `w̄` is exactly 1 at weights of 0 and 1.

**Decayed logistic Fisher information, log-odds clamp, and `max_step`.** Under `loss="logistic"` with a finite `half_life`, `n_i` accumulates predictable Fisher information $p(1 - p)(z_i w / \bar w)^2$ instead of realized $g_i^2$. That removes correlation between the step denominator and the row's own target so rare-event probabilities stay calibrated. Clamping log-odds $z^\top \beta$ to $\pm 30$ before `sigmoid` keeps predictions inside $(0, 1)$ so gradients do not underflow after separable windows. `max_step` bounds each coordinate's single-row working move $|\Delta \beta_i|$ (default `1.0` under decayed logistic, `float("inf")` under `half_life=inf` or `loss="squared"`).

**Aged proximal prior and telescoping rate.** Because round 0's `beta / alpha` starts in `d` and `n` decays by $\lambda_t^2$, `d_i` telescopes at every step to $p_t (\beta / \alpha) + \sqrt{n_i} / \alpha$, where $p_t$ is cumulative decay since the target's first learned row. Without decay ($\lambda_t = 1$), `r_i` equals $(\beta + \sqrt{n_i}) / \alpha$, matching river's `FTRLProximal` on every slope (and every coordinate when `fit_intercept=False` or `l1 = l2 = 0`).

**Standardization and squared-loss target spread (`s_y`).** Under the default `standardize=True`, steps run on features standardized by their running moments (matching `sgd`), so `l1`, `l2`, `alpha`, and `beta` act in units of each feature's spread. Under `loss="squared"` with `standardize=True`, `ftrl` also tracks each target's running exponentially weighted spread `s_y` (centered at mean `m_y` with an intercept, or root mean square without one), scaling `alpha` by `s_y` so predictions stay equivariant to target scaling as well as feature scaling. Internal state stays standardized while `coef` maps back into raw feature units using current moments. Pass `standardize=False` to operate in raw feature and target units.

#### Example

**`l1` zeroes out noise features while keeping true features.** Here a `0/1` target depends on 5 of 50 features, and `ftrl` isolates those 5 while classifying the second half out-of-sample:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a binary target driven only by x0 through x4 out of 50 features.
rng = np.random.default_rng(8)
n, k = 20_000, 50
x = rng.standard_normal((n, k))
logit = x[:, :5] @ np.array([1.5, -1.0, 1.0, 0.8, -0.8])
up = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
names = [f"x{i}" for i in range(k)]
pl.DataFrame(x, schema=names).with_columns(up=up).write_parquet("clicks.parquet")

# Fit sparse online logistic regression across all 50 features.
sparse = rp.spec.ftrl(
    "sparse", targets=["up"], features=names, half_life=float("inf"),
    l1=300.0,                      # zero coefficients whose accumulated gradient stays within 300
    strict_binary=True,            # refuse targets outside {0, 1}
)
bank = rp.ModelBank([sparse])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("clicks.parquet")))
# Collect nonzero feature slopes after learning.
slopes = bank.coef().filter(pl.col("term") != "intercept")
kept = slopes.filter(pl.col("coef") != 0.0)["term"].to_list()
# Measure out-of-sample accuracy on the second half of the stream.
p_up = out["sparse"].struct.field("pred_up")      # out-of-sample predicted probabilities
hits = ((p_up > 0.5).cast(pl.Float64) == out["up"])[n // 2:].mean()
print(f"coefficients left nonzero: {len(kept)} of {slopes.height}: {kept}")
print(f"rows of the second half classed right, out-of-sample: {hits:.2f}")
```

```text
coefficients left nonzero: 5 of 50: ['x0', 'x1', 'x2', 'x3', 'x4']
rows of the second half classed right, out-of-sample: 0.81
```

`l1` preserves all five active features and sets all 45 noise slopes to exact zero.

#### See also

Related models and tuning guides:

- [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs): mean-scale L1 regularization path solved from running sums.
- [`sgd`](#sgd--stochastic-gradient-descent): gradient steps across six loss functions.
- [Choose `ftrl`'s penalties](../how-to/choose-ftrl-penalties.md): understanding how `l1` and `l2` interact with decay.
- [Choose a learning rate](../how-to/choose-a-learning-rate.md#choose-ftrls-alpha): tuning `alpha` for responsiveness after breaks.
- [Scale a feature by its spread](../how-to/scale-a-feature-by-its-spread.md): centering and scaling features before unstandardized `ftrl`.

#### Notes

**Reference parity.** With decay off and `standardize=False`, `ftrl` matches river's `FTRLProximal` row by row to `1e-12` when `fit_intercept=False` or `l1 = l2 = 0`. Under those same conditions it matches Vowpal Wabbit's `--ftrl` within single precision. Vowpal Wabbit applies `--l1` and `--l2` to its constant feature, whereas `ftrl` leaves the intercept unpenalized.

### `fm` — factorization machines

*API:* [`rheon.spec.fm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.fm) — *Rust:* [`fm.rs`](../../crates/rheon-core/src/fm.rs) — *Outputs:* [fields](../OUTPUTS.md#fm)

A linear fit plus a weight for every pair of features, each pair's weight the dot product of the two features' latent vectors, fitted by one gradient step a row (Rendle 2010); with `fields`, the field-aware form (Juan et al. 2016). It standardizes the features itself, so no feature's unit, nor the target's or the weights', changes the fit.

| property | specification |
|---|---|
| **Use when** | A target depends on products of features, as a rating depends on a user and an item, and the pairs are too many, or too rarely seen, to fit a weight each; use [`sgd`](#sgd--stochastic-gradient-descent) for a linear fit by the same step. |
| **Inputs & outputs** | `targets`, `features`, optional `fields` → `pred_<t>`, `resid_<t>`, `coef` (the linear part). |
| **Cost & state** | $`O(k\,n_f F)`$ per row; $`8(9 + n_f + n_f F k)`$ bytes a target and at most $`8(6 + 6 n_f)`$ a group. |
| **Decay & window** | `half_life` decays `weight_sum`, the `min_weight` gate, the means and spreads, and through them the rate; the weights and latents themselves do not decay; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals the linear part's unknowns (`k + fit_intercept`), as `sgd`'s. |

Here $`k`$ is `n_factors`, $`n_f`$ the features' count and $`F`$ the fields' count (1 for the plain form). A pair seen rarely borrows its weight from every other pair each of its features joins, which is what lets a factorization machine predict a user's rating of an item the user has not rated. A target far outside its spread is read at a bound, and a row with a feature that far out is predicted as given but teaches no coefficient, so one wild value, or a short run of them, leaves the fit where it was. Heavy-tailed features lose ordinary rows to that bound at a short `half_life`, and `summary()` counts them in `n_passed_over`. Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.fm), and output fields in [OUTPUTS.md](../OUTPUTS.md#fm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each target's machine has the intercept $`w_0`$, the weights $`w_i`$ and latents $`v_{i,f} \in \mathbb{R}^k`$ for each field $`f`$, with $`f_i`$ the field of feature $`i`$; the plain form is the one of a single field. Each feature has a decayed mean $`m_i`$, a decayed standard deviation $`s_i`$ and a center $`c_i`$ near the mean. For a row $`x`$ of weight $`w`$ and target $`y`$, with $`\bar w`$ the weights' own size (as `sgd`'s), $`\lambda W`$ the target's decayed weight, $`s_y`$ its standard deviation (1 under the logistic loss):

```math
\begin{aligned}
a_i &= x_i - c_i, \qquad z_i = (x_i - m_i)/s_i \\
\eta &= w_0 + \sum_i w_i a_i + s_0 \sum_{i<j} \langle v_{i,f_j}, v_{j,f_i} \rangle\, a_i a_j \\
p &= \eta \ \text{(squared)}, \qquad p = \sigma(\eta) \ \text{(logistic)}, \qquad e = (p - y)\, w/\bar w \\
g &= \texttt{learning\_rate} / (1 + \lambda W/\bar w)^{\texttt{power}}, \qquad h = g \ \text{(squared)}, \quad 4g \ \text{(logistic)} \\
w_i &\leftarrow w_i - \gamma h\, (e z_i/s_i + \texttt{l2}\, w_i), \qquad \Delta_i \ \text{the change of} \ w_i \\
w_0 &\leftarrow w_0 - \gamma \max\!\Big(h, \frac{\bar w}{\textstyle\sum w}\Big) e - \sum_i (m_i - c_i)\, \Delta_i \\
v_{i,f} &\leftarrow v_{i,f} - \gamma h\, \texttt{latent\_rate}\; \frac{e\,(z_i/s_i)\, C_{i,f} + \texttt{l2\_latent}\, s_y v_{i,f}}{s_y + s_0 T_{i,f}} \\
C_{i,f} &= \sum_{j \neq i,\, f_j = f} v_{j,f_i} a_j, \qquad T_{i,f} = \sum_{j \neq i,\, f_j = f} \lVert v_{j,f_i} \rVert^2 s_j^2
\end{aligned}
```

Every parameter steps from its value before the row, and each step is divided by an estimate of that parameter's curvature: $`s_i^2`$ for a weight, $`(s_y + s_0 T) s_i^2`$ for a latent. That is what makes one `learning_rate` serve any units. At the defaults (`learning_rate` 1, `power` 1) the rate $`g`$ is the weight a decayed mean gives a new row, so the linear part's memory is `half_life`'s. The intercept steps at the features' means and is held at their centers, which is the sum in its line; $`\sum w`$ is the target's weight so far, undecayed, and the floor it gives is the squared loss's alone. The sums over pairs are Rendle's identity, applied between fields.

**The latents' rate.** `latent_rate` (default 8) makes the pairs' memory about 8 times shorter than `half_life`. On simulated streams of 20,000 rows at a `half_life` of 100, the error at 8 was 1.6 to 2 times the error at 1 where the truth stood still, and 15% to 50% lower where it turned over 5,000 rows. Lower it where the pairs' weights are steady and `half_life` is a small part of the stream. Latents start near 0, where they grow slowest, so a low rate finds the pairs late. Under a still truth 1 was worse than 8 at a `half_life` of 1,000, and at an infinite one 8 was the best of 1, 2, 4 and 8.

**The pairs' scale.** $`s_0`$ puts the latents in the target's units. It is the value of $`s_y`$ on the row that makes $`s_y`$ known, by the test below with the target's rows counted without decay, because the first two targets can lie any distance apart. No pair is read before.

**The cap.** $`\gamma = \min(1, 1/q)`$, where $`q`$ is the share of the row's own error the step would take away. Above 1 the step would overshoot the row's own target, and rows like that, left alone, make the fit run away.

**The intercept.** Under the squared loss a target's first row is its intercept, and the intercept's gain never falls below a running mean's, so a target far from 0 is met at once.

**The center.** A pair's product depends on where its features are measured from, so `coef` gives each weight as the feature's effect where every other feature is 0. Inside, the model measures from $`c_i`$, which moves to $`m_i`$ once they are more than $`s_i/10`$ apart; the weights move with it, and no prediction changes.

**A spread not yet known.** While $`s_i`$ rests on too few rows (a relative standard error above 0.3), the model reads $`z_i`$ in place of $`a_i`$ and holds the coefficients per standard deviation; once $`s_i`$ is known they are divided by it. A column whose varying rows are rarer than the memory, such as a rare category under a short `half_life`, goes back to the first form: its spread decays toward 0 between its rows, and a step divided by it would run away.

**A target far off.** Under the squared loss, a target so far off that its row alone would more than double the target's variance is read at the distance where the variance at most doubles, once that variance is known. With $`m_y`$ and $`s_y`$ from before the row, and $`\nu`$ the row's share in them, that is $`m_y \pm s_y/\sqrt{\nu}`$ in place of $`y`$ once $`\nu (y - m_y)^2 > s_y^2`$, the test taking the row at a weight of at most $`\bar w`$. The rows before count for at least $`\bar w`$, or for all the weight the target has had if that is less, so the first row after a gap or an absence is read against half of what came before. A lone outlier then moves the intercept by about one standard error. Rows past the bound that follow each other are held to twice the square each time, as a feature's are below, and until one is within it the run's later rows teach that target nothing. A real change of level is so followed some rows later: 8 rows for a change of 100 standard deviations at a `half_life` of 30. `resid_<t>` is against $`y`$ itself. "Known" is the features' test above over the target's decayed rows, with $`s_y \ge \sqrt{\varepsilon}\,\lvert m_y \rvert`$: a target that stands still leaves a spread under that, the rounding of its level, and the rows after it are taken whole. Below a half-life of about 6 rows a normal target's spread is never known, so an outlier is taken whole there.

**A feature far off.** A row with a feature so far off that its value alone would more than double that feature's variance, $`\nu (x_i - m_i)^2 > s_i^2`$ with $`\nu`$ the row's share as above, teaches no coefficient. It is predicted as given, and enters that feature's mean and variance at the distance where the variance at most doubles, or as it is where that is nearer. A light row is held to its share of the lightest memory it steps, the features' or a target's. The first row after a long gap, and a target's first row after an absence, take a whole step whatever they weigh. Such a row has the bound of a row of weight $`\bar w`$, and no row has a tighter one. After a gap of some 4 half-lives or more, too few rows bear on a feature's spread for a bound from the second row to about the fifteenth, and a far value there is learned like any other. A `gap_cap` of 3 half-lives avoids that. The bound is about $`1.2\sqrt{\texttt{half\_life}}`$ standard deviations: 6.6 at a `half_life` of 30, 12 at 100, and without decay the square root of the rows so far. Learned, such a value would stretch some latents far past what their pairs need, and those pairs would then fit noise.

When rows past the bound follow each other, only the length of the run tells bad values from a new level. Its $`r`$-th row, from the second on, is learned as the new level once $`\nu (x_i - m_i)^2 \le 2^{r-1} s_i^2`$, with $`s_i`$ from before the run, and until then the run's later rows are left out of the feature's mean and variance. A run $`L`$ standard deviations off is passed over for about $`1 + \log_2(\nu L^2)`$ rows: at a `half_life` of 30, 8 rows at 100 and 35 at a million. A shorter run leaves the fit where it was, and a longer one is learned. A row within the bound ends a run, and so does a gap in the clock that leaves all earlier rows less weight than one row has.

Far values that recur among ordinary rows each start a run of their own, as do those of one run whose labels come late, with other rows learned between them. Nothing tells them from a rare category, which has to be learned: the variance grows with each until one is let in, and the fit pays for it. With one ordinary row between them, the error over the untouched stream's, in blocks of 10 half-lives after the last far value (of 1,000 rows without decay; medians of 8 streams):

| Far values, standard deviations off | `half_life` | Error, times the untouched stream's |
|---|---|---|
| 5 feature values, 1e6 | 30 | 1, 1, 1, 1 |
| 20 feature values, 1e6 | 30 | 3, 96, 22, 1 |
| 10 feature values, 100 | 100 | 17, 2.6, 2.4, 2.5 |
| 5 feature values, 100 | none | 36, 19, 21, 27 |
| 5 target values, 1e6 | 30 | 5.8, 1, 1, 1 |
| 20 target values, 1e6 | 30 | 968, 1.6, 1, 1 |
| 20 target values, 1e6 | none | 3,100, 2,600, 2,000, 1,900 |

With no bound on the features and no rule for runs, the same streams were mostly no better off. Only 10 feature values 100 standard deviations off at a `half_life` of 30 were clearly worse with them: 1.5 in the last block against 1. Null such values, or give their rows weight 0, where they are known to be wrong.

Heavy-tailed features pass the bound with nothing wrong in them, mostly at a short `half_life`. Of the rows of 10 independent features, this share taught no coefficient:

| `half_life` | 8 | 10 | 20 | 30 | 100 |
|---|---|---|---|---|---|
| normal | 2.6% | 0.7% | 0% | 0% | 0% |
| Student t, 3 degrees of freedom | 16% | 13% | 4.2% | 2.1% | 0.3% |
| lognormal | 31% | 25% | 9.7% | 5.2% | 0.7% |

`bank.summary()` counts them in `n_passed_over`, with the rows held back in a run of far targets. With 5 lognormal features the median error was 9% to 13% larger than with no bound at a `half_life` of 10, 6% to 8% at 20, and 3% to 6% at 30. If the count is a large share of the rows, lengthen `half_life`, or pass the feature through a transform that shortens its tail, such as a logarithm.

**Features that change level or unit.** `fm` learns a function of the features as given, so the pairs carry over a change of level: $`x_1 x_2`$ grows by $`100\,x_2`$ once $`x_1`$ is 100 higher. If the target depends on each feature's distance from its recent level, pass that distance as the feature. A change of unit part way through a stream leaves that feature's latents too long or too short for it, and the fit may stay worse than a fresh start's. For one break in level or unit, reset at it with `emit_drift=True, drift_action="reset"` ([Act on a break](../how-to/detect-a-break.md#act-on-a-break)), or end the session there. At a half-life much longer than the wait since the break, the fit does not recover by itself.

**Starting again.** A target starts again from its first draws, with its intercept at its decayed mean, on either of two conditions. One is a row whose prediction or step would not be finite. The other is latents so long that their products cancel past half a double's digits, $`s_0 \sum_{i,f} \lVert v_{i,f} \rVert^2 s_i^2 > s_y/\sqrt{\varepsilon}`$ over the latents a pair reads, with $`\varepsilon`$ a double's precision. No later step shortens such latents. There a value inside its feature's bound is in $`s_i^2`$ at the share its step takes, so one far off on a row of next to no weight starts nothing again. Both take values many orders of magnitude past the stream's own, or a target whose spread falls that far. A target that stands still meets neither. Its decayed mean stops a few units in the last place short of the level, so its spread stays at rounding and does not reach 0; where $`s_y`$ is not known, or is below $`\sqrt{\varepsilon}\,\lvert m_y \rvert`$, $`\max(s_y, s_0)`$ is read in its place. A target about 0 whose spread falls by about 1e12 for a spell does start again, and is a few percent less accurate for some time after the spell (3% at a `half_life` of 30).

**Initial latents.** Every latent starts at an independent normal draw from a counter-based generator keyed by `seed`, the spec's name, the group's key and the target, so a group's draws are the same whatever its chunks and on every platform. A feature's draws go by its place in `features`, so another order of the features is another start. `init_scale` (default 0.01) is the standard deviation of the pairs' sum they give, in the target's spreads. They cannot start at 0: there every latent's gradient is 0, and the pairs would never learn.

**Approximate, not convex.** A pair's weight is a product of parameters, so the loss has many minima: two seeds settle on two sets of latents. The fit is the one these gradient steps reach from the seed's draws, as every online factorization machine's is. When the pairs are few enough to give each its own column, [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) on those columns is exact and more accurate.

<a id="glm--generalized-linear-models-poisson-gamma-binomial-tweedie"></a>
### `glm` — generalized linear models

*API:* [`rheon.spec.glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) — *Rust:* [`glm.rs`](../../crates/rheon-core/src/glm.rs) — *Outputs:* [fields](../OUTPUTS.md#glm)

Online generalized linear models updated via one Fisher-scoring (IRLS) Newton step per row.

| property | specification |
|---|---|
| **Use when** | Target variance scales with the mean — counts (`"poisson"`), positive amounts (`"gamma"`), proportions (`"binomial"`), zero-inflated totals (`"tweedie"`), overdispersed counts (`"negative_binomial"`), or long-tailed positive amounts (`"inverse_gaussian"`), with optional `offset` or `exposure`; use [`sgd`](#sgd--stochastic-gradient-descent) for $O(k)$ steps. |
| **Inputs & outputs** | `targets`, `features`, optional `offset` and `exposure` → `pred_<t>` (on target scale), `resid_<t>`, `coef`. |
| **Cost & state** | $O(k^3)$ Cholesky Newton step per row per target, or two triangular solves per row between solves under `solve_every`; $O(k^2)$ Gram (+ temporary initial refit buffer). |
| **Decay & window** | `half_life` decays weighted Gram `G` (ridge stays un-decayed); refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` equals unknowns (`k + fit_intercept`); `max_error_inflation` opt-in; adaptive initial IRLS refit; withholds `not_identified` or `outside_link_range`. |

Use `glm` when target variance scales with the mean or targets are bounded. Supported families cover counts (`family="poisson"`), strictly positive prices or durations (`"gamma"`), `0/1` or proportional targets (`"binomial"`), zero-inflated non-negative totals (`"tweedie"`), overdispersed counts (`"negative_binomial"`, `Var(y) = μ + αμ²` at a given `alpha`), and positive amounts whose spread grows as `μ^{3/2}` (`"inverse_gaussian"`). Predictions return on the target's natural scale. Each row takes `O(k³)` per target for `k` coefficients (one Cholesky factorization). Use [`sgd`](#sgd--stochastic-gradient-descent) (`loss="poisson"` or `"logistic"`) for `O(k)` gradient steps on the same likelihood.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm), and output fields in [OUTPUTS.md](../OUTPUTS.md#glm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each target maintains a weighted Gram `G` and coefficient vector `β`. With pre-row linear index `η = zᵀβ`, mean `μ = g⁻¹(η)` through link `g`, variance function `V`, and diagonal penalty `P`:

```math
\begin{aligned}
W &= \frac{1}{g'(\mu)^2 V(\mu)}, \qquad \tilde{z} = \eta + (y - \mu)\, g'(\mu) \\
G &\leftarrow \lambda G + w\, W\, z z^\top \\
\beta &\leftarrow \beta + (G + P)^{-1} \cdot w\, W\, (\tilde{z} - \eta)\, z
\end{aligned}
```

**Standardized ridge penalty and links.** `P` equals `0` on the intercept and `R·sᵢ` on slope `i`, where `R` is `ridge` and `sᵢ` is feature `i`'s decayed variance about its mean (or mean square without an intercept) under the default `standardize=True`. That adds `R` pseudo-rows in natural units so `x`, `1000·x`, and `x + 10⁴` predict identically. Leaving the intercept unpenalized matches glum and scikit-learn (penalizing it biases a `0.1%` event rate upward by `1.6×` even at `10,000` rows). `standardize=False` puts `R` on every slope in raw units, and `standardize=None` scales by each feature's mean square about `0`. The score `w·W·(z̃ − η)` simplifies analytically (`w·(y − μ)` for Poisson and binomial), and `pred` emits `μ` before learning. Supported links cover canonical and alternative choices per family: `"log"`, `"identity"`, and `"sqrt"` for Poisson; `"log"`, `"inverse"`, and `"identity"` for Gamma; and `"logit"`, `"probit"`, `"cloglog"`, and `"identity"` for binomial. Negative binomial takes `"log"` and `"identity"`, while Tweedie takes `"log"` and power `μ^(1 − p)` (with `"identity"` also available for inverse Gaussian at `var_power = 3`).

**After a long gap.** The fit goes on from its coefficients: `G` has decayed, so the next rows move them as they would a new stream's. The scales `sᵢ` alone are held up. A row updates them at the share `f = w / (H + w)`, where `H` is the weight of the rows before it, aged to it. Once `H` has faded, `f` is near `1` and `sᵢ` is read off one row. A variance about the mean of one row is `0`, which leaves the slopes unpenalized just when the rows say least about them. So a history that shows a spread, and weighs less than the row and less than one of the target's own rows, enters at `H = w`. The first row after the gap then moves `sᵢ` halfway, `(sᵢ + d²/2) / 2`, with `d` its distance from the mean. The scales set the units `ridge` is read in and are no part of the likelihood, so the rows before the gap get no more weight in the fit.

**Probit, complementary log-log, negative binomial and inverse Gaussian.** The probit reads `μ = Φ(η)`, a latent normal crossing a threshold. The complementary log-log reads `μ = 1 − e^{−e^η}`, the chance that a Poisson count of mean `e^η` is not `0`. A binomial event per period under it is the discrete-time form of a proportional-hazards model, its coefficients log hazard ratios, and an exposure `u` gives `1 − e^{−u e^η}`. Both are clipped where their mean is about `1e-13` from its bound, as the logit is at `|η| = 30`, and their weights are formed from `η` rather than from `1 − μ`, which near `1` keeps few digits. The negative binomial (NB2) has `V(μ) = μ + αμ²`, `W = μ/(1 + αμ)` under the log link. Its `alpha` is given, not fitted: a one-pass fit has no step that moves it without the rows it has already passed. A fit of past data (statsmodels' `NegativeBinomial`) estimates it. Its level waits until the intercept's standard error, `√((1/ȳ + α)·Σw²/(Σw)²)`, is under `max_se`. The inverse Gaussian is the Tweedie family at `var_power=3`, the same variance and unit deviance `(y − μ)²/(yμ²)`, fitted to the bit alike; its canonical `μ^{−2}` is the `"power"` link. Pairs outside statsmodels' `safe_links` are refused, except the domain-restricted links held inside their open range by exact per-row proximal steps. Those allowed pairs are Gamma `"inverse"`, Tweedie `"power"`, Poisson `"sqrt"`, and `"identity"` for Poisson, Gamma, binomial, negative binomial, and inverse Gaussian (`var_power = 3` only). The binomial's `"log"` link, any positive family's `"logit"`, `"probit"` or `"cloglog"`, and `"identity"` on non-inverse-Gaussian Tweedie powers are refused. A refit of every row matches statsmodels' `GLM` with the same family and link at the decayed weights to within `1e-7` of a standard error, and the one-pass fit after the default refit lands within `0.25` of one.

**Offset and exposure.** `offset="o"` adds a column to each row's linear index, `η = zᵀβ + o`, with its coefficient held at `1`. `exposure="u"` adds `ln u`, so under the log link a count over a time at risk, an area or a population has mean `u·e^{zᵀβ}`. Passing the rate as the target and the exposure as `weight` instead reads each row as one observation of weight `u`, so its standard errors come out about `√u` too wide and the gate opens late. The offset is known before the target, so `pred` includes the row's own. Each is read as a feature is: a null skips the row, and an exposure at or below `0` refuses the chunk. Under the log link a row of mean `e^o μ` is, to the family's likelihood, a row of `y e^{−o}` with mean `μ` at weight `w e^{(2−p) o}`, since the Tweedie's unit deviance scales as `d(cy, cμ) = c^{2−p} d(y, μ)`. So the level a target waits for takes every row at its rate, and its first pass stays exact. Under the logit, inverse and power links rows with different offsets share no single mean, so a target starts at once, as one without an intercept does, and the gate holds it. A refit of every row matches statsmodels' `GLM(offset=, exposure=, var_weights=)` at the decayed weights to rounding.

**Link-scale standard-error gate (`max_se`).** Under `"log"`, `"logit"`, `"probit"`, or `"cloglog"`, any prediction whose standard error on the link scale exceeds `max_se` (default `1`) is withheld as `not_identified` while the row is still learned. The variance reads $`\varphi s^2`$, where $`s^2 = \rho\, z^\top A z + (1 - \rho)\, z^\top A P A z`$, $`A = (G + P)^{-1}`$, and $`\rho`$ is the sampling-variance share of $`A`$ under decay. Because decay never shrinks `P`, null-target rows never open the gate. A row off the sole observed value of a zero-variance feature is also withheld regardless of `ridge`, catching early queries outside a tight cluster and the first move of a previously constant feature. `emit_se_eta=True` emits `se_eta_<t>`, the standard error the gate checks, while `max_error_inflation` and `emit_error_inflation` read $`\sqrt{1 + W(\hat\eta(x))\, s^2}`$ (off by default).

**Judging a probability by its own error (`se_gate`).** For the binomial with the logit link, `se_gate="probability"` gives a row past `max_se` a second test. A probability near `0` or `1` hardly moves with its log-odds, so it can be well determined where its log-odds is not. The row is served when the expected excess log loss of its probability is at most what a log-odds of `0` has at `max_se` (`0.0937` nats at `1`):

```math
E\bigl[\mathrm{KL}(F(Z) \,\|\, F(\hat\eta))\bigr] \le R(\mathtt{max\_se}), \qquad Z \sim N(\mu, s^2), \qquad \mu = m + c\,(\hat\eta - m)
```

`F` is the logistic function and `s` the standard error `se_eta_<t>` reports. `m` is the decayed mean of the target's recent `η̂`. `c = max(0, 1 − A₀/A₂)` is the share of their spread that their standard errors do not explain, from the decayed sums `A₀ = Σw` and `A₂ = Σw((η̂ − m)/s)²`. Pulling `η̂` toward `m` matters because the extreme log-odds of a thin fit are mostly its own error. The probability emitted does not change, only whether it is.

The trade-off is what happens when a signal dies. On simulated streams with known probabilities, the rows the setting added had these mean excess log losses:

| stream | rows added | their error, nats | the default's rows |
|---|---|---|---|
| log-odds that spread widely or sit away from `0` | `2%` to `43%` | `0.002` to `0.035` | `0.019` to `0.047` |
| a weak signal, even classes | under `0.5%` | `0.11` to `0.17` | `0.02` to `0.06` |
| three half-lives after every slope falls to `0` | `10%` to `16%` | `1.9` to `2.2` | `0.10` to `0.14` |

Keep the default where a signal can vanish and a confident wrong probability is costly.

**Dispersion, trigamma cuts, and Tweedie zero-fraction floor.** For Poisson and binomial, $\varphi = 1$. When observed event counts are small, level identification uses the exact observed-count trigamma variance $1 / (m - \tfrac{1}{2})$ (Poisson) and $1 / (m_1 - \tfrac{1}{2}) + 1 / (m_0 - \tfrac{1}{2})$ (binomial), and the SE gate bounds plug-in Fisher information $G_{00}$ by observed weighted events so an upward-biased mean cannot understate its own standard error. For Gamma and Tweedie, $\varphi$ is estimated from pre-row unit deviances $d(y, \hat\mu)/(1 + W s^2)$, weighted by the noise share $1 / (1 + W s^2)$ and initialized from the refit's deviance (Tweedie) or closed-form shape estimate `1/a` (Gamma). To avoid selecting low draws, the gate evaluates the one-sided chi-square upper bound $\tilde\varphi \nu / \chi^2_{\nu, 1 - c}$ at `c = dispersion_confidence` (default `0.95`), floored by Pearson's estimate $(y - \hat\mu)^2 / (V(\hat\mu)(1 + W s^2))$ on well-determined rows ($\varphi_U s^2 \le 1/16$). A row that finds less than one row of history, as the first one after a long gap does, is judged at the decayed `G`: the cut is $\lambda/16$, `λ` the decay since the row before. Its squared residual can measure how far the level moved over the gap and not the noise, and in the floor it would withhold the rows after it for many half-lives. For compound-Poisson Tweedie ($1 < p < 2$), where zeros can dominate and pull saddlepoint deviance low, the gate also computes the exact compound-Poisson zero-fraction dispersion upper bound and takes the larger of the deviance and zero-fraction bounds. A Tweedie fit stays withheld until its first positive target because zeros alone do not separate $\mu^{2-p}$ from $\varphi$.

**Tracking offline IRLS.** Without decay, this recursion acts as online penalized IRLS with working weights `W` evaluated at pre-row fits, tracking statsmodels' `GLM` with `freq_weights`. Freezing working weights introduces an asymptotic drift of roughly `k·ln(n/n₀)/(2·μ̄·n)`—corrected for Poisson and binomial by a second-order term—plus an early-row bias removed by initial refitting.

**Exact per-row deviance minimization for domain-restricted links (`inverse`, `power`, `identity`, `sqrt`).** `"inverse"`, `"power"`, `"identity"` (positive families) and `"sqrt"` require `η > 0`, and `"binomial"` with `"identity"` requires `0 < η < 1`. On an extreme target (such as a Gamma observation `1000` times its mean), a plain Fisher step can push `β` outside the link domain and halt learning. After the initial refit, each row minimizes its exact penalized deviance—`w·d(y, μ) / 2` plus `(b − β)ᵀ(G + P)(b − β) / 2`—over the link's open domain. Including `R` on the intercept in `P` anchors the prior fit. Set `A = (G + P)⁻¹` and `q = zᵀA z`. For `"inverse"`, `"power"`, `"poisson"` with `"identity"` or `"sqrt"`, and `"binomial"` with `"identity"`, the one-dimensional objective is strictly convex (`"poisson"` and `"gamma"` inverse solve in closed form). For `"gamma"`, `"negative_binomial"`, and `"inverse_gaussian"` under `"identity"`, the deviance in `η` is non-convex and can have two local minima. Partitioning `(0, max(η, y)]` by the cubic or quartic derivative numerator's critical points into at most three monotonic intervals locates every local minimum and selects the global minimum:

```math
\begin{aligned}
\beta &\leftarrow \beta + \frac{u - \eta}{q}\, A z \\
G &\leftarrow \lambda G + w \min\!\bigl(W(\eta),\, W(u)\bigr)\, z z^\top
\end{aligned}
```

Because `u` stays inside the link's open domain without overshooting the observation (even from zero coefficients if `refit_budget` skips the refit), `η` never steps past `0` (or past `1` for binomial `"identity"`). `max_step` bounds `|u − η|`, and `min(W(η), W(u))` keeps curvature updates safe on non-monotone Fisher weights such as binomial `"identity"`. Under an offset, initial refits start at the offset midpoint `0.5 − 0.5·(min o + max o)` for binomial `"identity"` and above `−min o` for positive links whenever the average offset leaves a row outside the domain.

Evaluated against statsmodels' `GLM` across 16 adversarial streams of `3,000` rows (20 seeds each) after default refitting, the errors are small. On non-extreme adversarial streams (`η` near domain edge, rare categories near `0`, feature-sorted arrivals, heavy noise, misspecified means, zero weights), median errors sat at `0.03`–`0.21` standard errors. At 20 features and `10,000` rows, median error was `0.58` (worst `0.11`–`0.86` across the non-extreme cases). On extreme outlier streams (a target `1000×` its mean or initial target `1e6`), median errors were `0.8` to `1.6` standard errors (worst `6.2`, at most `16` null predictions after refit). Plain Fisher steps on those same streams drifted up to `58` standard errors with up to `933` null predictions.

**Target scaling under inverse, power and identity links.** Because coefficients scale as `1/μ` (`"inverse"`), `μ^(1 − p)` (`"power"`), or `μ` (`"identity"`, whose Fisher weight `1/V(μ)` shrinks as `μ` grows), rescaling target units changes how strongly `ridge` pulls toward zero. On the `3,000`-row benchmark (`ridge=1`), error versus unpenalized statsmodels `GLM` grew from `0.06` standard errors at `η ≈ 0.5` to `1.1` at `η ≈ 5` and `36` at `η ≈ 50`. Under `"log"`, rescaling target units merely shifts the intercept by its log, and under `"sqrt"` on Poisson, Fisher weight `W = 4` is constant. For `"inverse"`, `"power"` or `"identity"` links, scale targets so `η` sits near `1`, or adjust `ridge`.

**Initial exact refit and algebraic-rank startup.** Before seeing full algebraic rank (`k_total` linearly independent rows across coefficients), underdetermined Fisher steps can diverge permanently—a Gamma row at very negative `η` steps by `y·e^|η|`, while an overestimated Poisson row starves curvature. `glm` therefore buffers each target's first learned rows, runs offline penalized IRLS once algebraic rank is reached, rebuilds `G`, and frees the buffer on commit. Under a finite `max_se` gate, any one-pass fallback non-converged start stays withheld as `not_identified` until an exact penalized IRLS fit installs cleanly or the refit commits.

**Adaptive refit commit criteria.** By default (when `refit_rows` and `refit_span` are unset), buffer checks double from `max(16, 2 k)` rows up to `max_state_bytes` with no fixed feature-width cliff. The refit commits once `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32` supplying half of `edf`), with every penalty pseudo-row ≤ `1/16` of its coefficient. Under `"log"`, `"logit"`, `"probit"`, and `"cloglog"` links, each row's `η` must stay pinned within `0.25` so 16 all-zero counts never commit an unidentified rate. It commits early if decayed weight from the previous check drops to `7.5%` or at the byte cap, installing intermediate exact refits along the way. Groups reserve `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults) and return that reservation once all of the group's refits finish so newly arriving groups can refit. Setting `refit_rows` fixes a row count (`0` disables refitting and activates `max_step = 1` instead). Under `"log"`, `"logit"`, `"probit"`, or `"cloglog"` beside an intercept, predictions stay withheld as `not_identified` until observed counts identify the level (`SE(g(ȳ)) ≤ max_se`, or `1/4` with no active refit). Once identified, the waiting recursion caps per-row `η` moves at `1`, withholding any row right after a capped step as `not_identified` until an uncut step or refit replaces it.

**Solving on a schedule.** `glm` takes a Newton step on every row by default. Under `solve_every` or `max_rows_between_solves`, each row is predicted and scored at the last solve's fit, adds its curvature to `G`, and adds its step to a running sum. Each solve solves the fit again at the penalty the features have moved to and takes the rows' summed step: one Fisher-scoring pass over the rows since the last. The schedule starts once a target's refit has run. The `"inverse"`, `"power"`, `"identity"` and `"sqrt"` links refuse it, since their exact row step is what keeps the fit inside the link's range.

**Exact upward steps under the log link.** An upward Fisher step scales as `y μ^(1−p)` (variance power `p`) and can overshoot the row's optimum `ln y`. Without a refit or step cap, single extreme targets destabilized `19` of `100` Gamma streams (`300` rows) and `56` of `100` Tweedie streams (`p = 3`). Even after default refitting, a `1000×` spike destabilized `23` to `43` of `100`. Whenever the startup step cap is inactive, upward rows move `η` to the exact penalized-deviance root in `(η, ln y]` (still bounded by `max_step`), eliminating divergence across all tested seeds. For `p ≤ 2`, every upward row solves this scalar root so steps grow monotonically with `y` (guarding only past `ln y` made Poisson `y = 3.509` step `1.255` vs `0.945` for `3.516`). For `p > 2`, only rows whose Fisher step would pass `ln y` take the exact root, and downward rows always take standard Fisher steps. Under `family="negative_binomial"` every upward row solves `u − η − w q (y − e^u)/(1 + α e^u) = 0`, which is the Poisson's equation as `α → 0`. Each exact upward step takes four or five scalar Newton passes and serves as a safety net alongside refitting or `max_step`.

**Optional post-refit step cap (`max_step = 1`).** Once the refit commits, steps are uncapped by default so online learning tracks offline GLM closely. Under `"log"`, a Fisher step shifts `η` by leverage times `y/μ − 1`, so an extreme feature vector or rare count (`y = 1` at `μ = 0.05`) can push `η` past `1`. Across 20 calm `4,000`-row streams, `max_step = 1` left Poisson and Gamma predictions unchanged and tracked 20× mean shifts just as quickly. After a `1000×` outlier, it cut mean `log μ` error over the next `200` rows from `1.08` to `0.32` (Poisson) and `0.95` to `0.32` (Gamma). Against full-stream offline fits *including* the outlier, `max_step = 1` sat farther for Poisson (`24` vs `15` standard errors at `4,000` rows) and closer for Gamma (`0.86` vs `2.6`). Closest caps were `1`–`2` for Gamma and `2`–`4` for Poisson. Because capping alters the estimand, it stays opt-in.

**Spans and memory bounds.** `half_life`, `gap_cap`, and `refit_span` accept numeric clock units (rows without a clock) or calendar durations, while `refit_rows` counts positive-weight rows. `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the exact clock (once at least one row per coefficient has arrived). On a unit clock, that covers `refit_span + 1` rows and matches `refit_rows = refit_span + 1` bit for bit. Both respect `max_state_bytes` (`256 KB` default, at most `max_total_bytes`). Count buffers validate at spec construction, whereas clock-span buffers check arrival size dynamically, warning once per group at half capacity and failing with the group and byte count if exceeded.

#### Example

**Predict Poisson count rates directly on the target's scale while learning log-linear coefficients.** Here true counts follow log-mean `0.5 + 0.3·x`:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate Poisson counts with true log-mean 0.5 + 0.3*x.
rng = np.random.default_rng(5)
x = rng.standard_normal(20_000)
y = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
pl.DataFrame({"x": x, "y": y}).write_parquet("counts.parquet")

# Fit an online Poisson GLM with no decay over the Parquet stream.
bank = rp.ModelBank([rp.spec.glm("pois", targets=["y"], features=["x"], half_life=float("inf"))])
bank.fit(pl.scan_parquet("counts.parquet"))
# Print fitted coefficients (on the log-link scale).
print({r["term"]: round(r["coef"], 2) for r in bank.coef().iter_rows(named=True)})
```

```text
{'intercept': 0.5, 'x': 0.3}
```

#### See also

Related models:

- [`sgd`](#sgd--stochastic-gradient-descent) (`loss="poisson"` or `"logistic"`): `O(k)` gradient steps on the same likelihood.
- [`ftrl`](#ftrl--online-logistic-regression): sparse online logistic regression.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares when target variance does not scale with the mean.

#### Notes

**Reference parity.** Across 5 seeds with `20` coefficients and matching `ridge`, `glm` matches statsmodels and glum closely. At `10,000` rows, largest gaps are `0.10` (Poisson), `0.15` (Gamma shape `2`), and `0.11` (Tweedie `p = 1.5`, dispersion `2`) standard errors. By `100,000` rows those tighten to `0.023`, `0.057`, and `0.058`, matching offline estimation error against true coefficients.

**Second-order correction for Poisson and binomial.** Pre-row working weights slightly favor rows predicted high, shifting expected scores by `½·μ''(η)·v` (predictive variance `v`) and the intercept by `k·ln(n/n₀)/(2·μ̄·n)` (`k` coefficients, mean `μ̄`, commit row `n₀`). For Poisson and binomial (known dispersion `1`), `glm` corrects each target by `y − ½·μ''(η)·v` (with `v` capped at `1/16`), cutting 20-coefficient Poisson error at `10,000` rows from `0.23` to `0.10` standard errors. Gamma and Tweedie omit this correction because computing `v` requires an unknown dispersion parameter.

**Fixed state footprint and no hard window.** Each target stores `k(k+1)/2 + k + 1` floats plus its temporary `refit_rows·(features + 2)` refit buffer, checked upfront against `max_state_bytes` (`256 KB` default, shrinking defaults automatically to fit). Because each row's contribution to `G` depends on the fit at arrival, removing old rows exactly would require retaining raw rows (`2,000` rows at `20` coefficients would take `384 KB` per target). `glm` therefore forgets via exponential decay rather than a hard window.

### `tobit` — censored regression

*API:* [`rheon.spec.tobit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tobit) — *Rust:* [`tobit.rs`](../../crates/rheon-core/src/tobit.rs) — *Outputs:* [fields](../OUTPUTS.md#tobit)

A linear fit to a target recorded only up to a limit (Tobin 1958): a value at or below a lower limit is known only to be there, and one at or above an upper limit likewise. A target may also be recorded as a bracket, a value known only to lie between two columns' values: interval regression, Stata's `intreg` and R's `survreg` on `Surv(lo, hi, type = "interval2")`. The likelihood (Amemiya 1973) is maximized one Newton step a row, in Olsen's (1978) parametrization, where it is concave.

| property | specification |
|---|---|
| **Use when** | A target piles up at a limit: spending that is zero for those who buy nothing, a measurement below a detection limit, demand capped by the stock on hand, a score at its ceiling. A least-squares fit ([`ewridge`](#ewridge--exponentially-weighted-ridge-regression)) of such a target is pulled toward the limit, and this one is not. Or a target is recorded as a band: an income bracket ticked on a form, a failure seen between two inspections. |
| **Inputs & outputs** | `targets` (columns, or brackets `rp.target(lower_bound=..., upper_bound=..., name=...)`), `features`, `left` and/or `right` (numbers) or `left_column` and/or `right_column`, optional `offset` → `pred_<t>` (the censored mean, the target's own), `resid_<t>`, `latent_mean_<t>`, `p_censored_<t>`, `coef` (the intercept, the slopes, then `sigma`). |
| **Cost & state** | $`O(q^3)`$ a row and target, $`q = k + 2`$ unknowns with the intercept: the sums' update and their Cholesky; $`8(q(q+1) + 3q + 27)`$ bytes a target once started, and $`8(p + 3)`$ bytes a row and target while its start buffers ($`8(p + 4)`$ where a target is a bracket), at most `max_state_bytes`. |
| **Decay & window** | `half_life` weighs each row's log-likelihood by $`w\lambda^{\text{age}}`$; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight` 0 with `max_error_inflation=sqrt(2)` active. The start withholds until its rows identify the likelihood and its Newton passes converge, naming `below_warm_rows`, `not_identified`, or `not_converged`; then the noise gate withholds while the fit's estimation error inflates the row's past `max_error_inflation`. |

With no limit given and every target a plain column, `left` is 0, R's `AER::tobit` default; `check()` warns of a target past a fixed limit (`past_limit`), whose rows are read as censored there. A row whose limits are not ordered (lower at or above upper) teaches nothing and has no censored mean, so its prediction is withheld (`outside_link_range`). Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.tobit), and output fields in [OUTPUTS.md](../OUTPUTS.md#tobit).

#### The update

The latent value is $`y^* = \tilde x'\beta + o + \sigma\varepsilon`$, $`\varepsilon \sim N(0, 1)`$, $`\tilde x = (1, x)`$, $`o`$ the row's offset (0 without one). With $`\gamma = \beta/\sigma`$, $`\theta = 1/\sigma`$, $`\psi = (\gamma, \theta)`$, $`t`$ the target (between the limits) or the limit it is at, less $`o`$, $`e = \theta t - \tilde x'\gamma`$, $`\tilde w = (\tilde x, -t)`$ and $`\lambda(a) = \varphi(a)/\Phi(a)`$, a row's log-likelihood, score and information are

```math
\begin{aligned}
\text{exact:}\quad & \ell = \ln\theta - e^2/2, & s &= e\,\tilde w + (0, 1/\theta), & I &= \tilde w\tilde w' + \mathrm{diag}(0, 1/\theta^2) \\
\text{at } L:\quad & \ell = \ln\Phi(e), & s &= -\lambda(e)\,\tilde w, & I &= \lambda(e)\,(e + \lambda(e))\,\tilde w\tilde w' \\
\text{at } U:\quad & \ell = \ln\Phi(-e), & s &= \lambda(-e)\,\tilde w, & I &= \lambda(-e)\,(\lambda(-e) - e)\,\tilde w\tilde w'
\end{aligned}
```

each concave in $`\psi`$, so the likelihood of any rows has at most one maximum. An exact row's log-likelihood is $`\ln\theta - (\tilde w'\psi)^2/2`$ exactly, so it needs no expansion; a censored row's is expanded to second order at the fit that read it. Each target keeps the sums, at the rows' weights $`v = w\lambda^{\text{age}}`$,

```math
\tilde G = \textstyle\sum v\,c\,\tilde w\tilde w', \qquad h = \sum_{\text{censored}} v\,(s + c\,\tilde w\tilde w'\psi_i), \qquad n_e = \sum_{\text{exact}} v,
```

$`c`$ the row's curvature (1 on an exact row) and $`s`$ and $`c`$ read at the fit $`\psi_i`$ before the row, and its fit is their maximum, of $`h'\psi - \tfrac12\psi'\tilde G\psi + n_e\ln\theta`$: with $`a = \tilde G^{-1}h`$ and $`b = \tilde G^{-1}e_\theta`$,

```math
\theta = \tfrac12\left(a_\theta + \sqrt{a_\theta^2 + 4 n_e b_\theta}\right), \qquad \psi = a + (n_e/\theta)\, b.
```

$`\theta > 0`$ by construction, so no step needs a guard. With no censored row this is the decayed least-squares fit and its maximum-likelihood $`\sigma`$ exactly. A row far out keeps all of its score, and a stretch of rows at a limit only fades the exact rows' $`n_e\ln\theta`$, which the sums hold exactly at every $`\theta`$. The outputs, with $`\mu = \tilde x'\gamma/\theta + o`$ (`latent_mean`), $`\sigma = 1/\theta`$ and $`g(a) = a\Phi(a) + \varphi(a)`$:

```math
\texttt{pred} = \mu + \sigma\, g\!\left(\frac{L - \mu}{\sigma}\right) - \sigma\, g\!\left(\frac{\mu - U}{\sigma}\right), \qquad \texttt{p\_censored} = \Phi\!\left(\frac{L - \mu}{\sigma}\right) + \Phi\!\left(\frac{\mu - U}{\sigma}\right),
```

a side without a limit adding nothing. `pred` is the mean of the target as it is recorded, so `resid`, `emit_metrics` and `conformal` read it as they read any regression's, and a comparison with `ewridge` on the same target is like for like. Emitted conformal interval bounds (`lo`, `hi`), realized `coverage`, and interval scores (`width`, `winkler`) are clamped or scored against the row's finite censoring limits `[L, U]` so an interval never extends past a limit where no recorded target can lie. Because every recorded target sits in `[L, U]`, clamping leaves marginal coverage unchanged while shortening intervals near the limits; coverage stays marginal over the stream (narrower residuals where `p_censored` is high, wider where it is low).

**The gate.** A fit is served where $`\sqrt{1 + \max\big(q/(n_{\text{eff,gate}} - q - 1),\ 2 R_{\text{Tobit}}(\hat\psi, u I^{-1})\big)} \le`$ `max_error_inflation` ($`\sqrt 2`$ by default). Here $`n_{\text{eff,gate}} = \min(W^2/Q,\ \theta^2\,\mathrm{piv}_\theta^2/(2u))`$ is the Fisher-equivalent count of rows placing $`\sigma`$, reading the Cholesky Schur-complement pivot $`\mathrm{piv}_\theta`$ of $`I = \tilde G + (n_e/\theta^2)e_\theta e_\theta'`$ capped by $`W^2/Q`$. It requires a positive score along $`\theta`$ when no exact row is present, and is infinite at $`n_{\text{eff,gate}} \le q + 1`$. For each row, $`2 R_{\text{Tobit}} = 2\,\mathbb{E}_{\psi \sim \mathcal N(\hat\psi, u I^{-1})}[\mathrm{KL}(p_\psi(\cdot\mid x, L, U)\,\|\,p_{\hat\psi}(\cdot\mid x, L, U))]`$ is the expected predictive KL divergence over the row's limits $`[L, U]`$, integrated under the exact $`2 \times 2`$ covariance of $`(\tilde x'\gamma, \ln\theta)`$ with $`\theta = \hat\theta e^\delta > 0`$. When uncensored it reduces identically to $`u\,a_x'I^{-1}a_x`$ ($`a_x = (\tilde x, -\tilde x'\gamma/\theta)`$) as scale uncertainty vanishes ($`s_{\ln\theta} \to 0`$), and `emit_error_inflation` writes $`\sqrt{1 + 2 R_{\text{Tobit}}}`$. Neither part alone keeps a thin fit from being served. On thin starts (first 150 rows, 8 seeds) at 3, 10 and 30 features, served rows lose 0.07, 0.15 and 0.32 nats against the truth (worst row 4.8 to 10.9). Serving every fit there lost 0.83, 1.02 and 10.56 nats (worst rows 201 to 4,450). It reads the rows in hand, so it opens again by itself after a gap or a censored stretch; under a half-life so short that the Fisher count on $`\sigma`$ never exceeds $`2q + 1`$, it never opens.

**What the gate withholds.** A group whose rows all sit at a single fixed limit has zero Fisher curvature on $`\sigma`$, so neither $`\sigma`$ nor the censored mean is identified and the group stays withheld (`not_identified`). Under a fixed limit, rows at the limit carry no curvature on $`\sigma`$. Measured at a half-life of 100 rows with the latent mean 10 noise deviations below the limit for 20 half-lives, the Fisher count on $`\sigma`$ drops below the floor after 2.8 to 3.2 half-lives across six seeds. That shuts the gate until exact rows return, reopening 11 to 38 rows after they do. Under `left_column`, `right_column`, or interval brackets, however, the spread of the limits or brackets carries Fisher information on $`\sigma`$ directly, so the gate opens and serves even streams with zero exact rows once the rows place the fit. In each case `max_error_inflation=float("inf")` serves every identified fit.

**The start.** A target predicts nothing until its buffered rows, fitted to convergence by Newton's method with step halving, give a fit whose information has a Cholesky factor (every pivot at least $`10^{-12}`$ of its diagonal) and whose Newton decrement is at the rounding floor. Rows all at one fixed limit do not tell $`\theta L`$ from the intercept (`not_identified`); exact rows on a line have $`\sigma \to 0`$ and no maximum (`not_converged`). No count of rows gates it: the fit is tried at each learned row from $`q`$ until one is taken, then at each doubling of the rows. A taken fit sets the sums to its rows' at it, whose maximum it is, and is refit at each doubling of the rows. The refits stop once every row's leverage is at most 1/16, the rows are sixteen a parameter, and the one-pass fit is within a quarter of a standard error of the last refit. Under a decay they stop once the last refit's rows have faded, whatever the leverages, since under a half-life the rows' Kish count stops near 2.9 half-lives. A buffer that fills its room freezes its oldest quarter into sums of the same form, which stand for those rows' likelihood at the fit (exactly for the exact rows), and goes on.

**Approximate.** Each censored row's expansion is read at the fit before it. On a stationary stream the fit after 6,000 rows is the decayed likelihood's maximum (scipy's, on the same rows and weights) within 0.02 of a standard error; across 30 seeds of 4,000 rows at no decay, within 0.16. Where the parameters drift, the one-pass fit lags the maximum: 0.9 of a standard error in the intercept at a half-life of 1,500 rows, on a drift of 1.5 noise deviations over 6,000 rows.

**Brackets.** A bracket `rp.target(lower_bound="lo", upper_bound="hi", name="income")` (in TOML, `{ name = "income", lower_bound = "lo", upper_bound = "hi" }`) says the row's value lies in `[lo, hi]`. A null, NaN or infinite end is open on its side, and both open is a null target: predicted, not learned. Equal ends are the value itself, read as a plain target is, so `[y, y]` gives the plain target `y`'s outputs to the bit. A row whose lower end is above its upper end teaches nothing, and `check()` counts it (`crossed_bracket`). The ends are the target: they are read at the row's known time and never in a prediction, and neither may be a feature or a limit column. The limits describe how a value is recorded and the bracket what is known of the recorded value, so the two compose. Each end is clamped into $`[L, U]`$, and an end that lands on a limit is open there; what is left is the set the latent value lies in. A bracket carries its own censoring, so no limit is assumed beside one; a plain target beside a bracket with no limit is refused. A row in $`[a, b]`$, both ends finite and apart, has the log-likelihood

```math
\ell = \ln\big(\Phi(e_b) - \Phi(e_a)\big), \qquad e_a = \theta t_a - \tilde x'\gamma,\quad e_b = \theta t_b - \tilde x'\gamma,
```

concave in $`\psi`$, its information of rank two, $`c_a\tilde w_a\tilde w_a' + c_b\tilde w_b\tilde w_b' + c_{ab}(\tilde w_a\tilde w_b' + \tilde w_b\tilde w_a')`$, which joins $`\tilde G`$ and $`h`$ as a censored row's does; one end open is a row at a limit, at the row's own end. `pred` and `p_censored` are of the spec's limits alone, since a bracket is known only with the target: with no limit `pred` is `latent_mean` and `p_censored` is 0. `resid` is written where the ends, once held to the limits, meet, and `zscore` on such a row strictly between the limits. Because the gate reads the Fisher information on $`\sigma`$ directly, a stream of brackets alone opens and serves under the default `max_error_inflation` once the rows place the fit. Measured with features over 6,000 rows of every kind, the fit is the interval likelihood's maximum (by scipy) within 0.013 of a standard error, and with no features within 0.008 of scipy's own `stats.norm.fit` of `stats.CensoredData`.

**Residual checks.** `resid` is centered, but about the censored mean it is a point mass at the limit beside a cut normal, whose variance and shape move with the chance of censoring. So the checks of a constant, normal residual (`emit_calibration`, `emit_breaks`, `emit_specification`, `emit_tails`, `emit_white`, `emit_arch_lm`) are refused. `sigma_<t>` (`emit_sigma`) is the fit's own $`\sigma`$ before the row, and `zscore_<t>` (`emit_zscore`) is $`(y - \mu)/\sigma`$ on a row whose target is exact, under the model a standard normal cut at $`(L - \mu)/\sigma`$ and $`(U - \mu)/\sigma`$, and null on a censored one.

### `isotonic` — a monotone function of one feature

*API:* [`rheon.spec.isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) — *Rust:* [`isotonic.rs`](../../crates/rheon-core/src/isotonic.rs) — *Outputs:* [fields](../OUTPUTS.md#isotonic)

Online isotonic regression of each target on one feature, maintaining the best non-decreasing (or non-increasing under `increasing=False`) function over all prior rows.

| property | specification |
|---|---|
| **Use when** | You calibrate a score or fit a monotone curve against one feature without assuming a parametric shape; use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) with splines for smooth multi-feature curves. |
| **Inputs & outputs** | `targets`, single-column `features` → `pred_<t>`, `resid_<t>` (no `coef`). |
| **Cost & state** | Local PAV repair proportional to touched block size; $O(m)$ distinct knots or active window rows capped by `max_state_bytes`. |
| **Decay & window** | `half_life` decays row weights via moving clock origin; supports exact `window_rows` and `window_size`. |
| **Warm-up & gates** | Default `min_weight=0`; queries outside observed range withhold `not_identified` under `out_of_bounds="nan"` (or clamp under `"clip"`). |

Use `isotonic` for monotone calibration—mapping raw model outputs to probabilities or rankings to expected values—whenever direction is known without assuming a parametric curve. It matches scikit-learn's `IsotonicRegression` on identical rows and weights across full streams, row or clock windows, or exponential decay.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic), and output fields in [OUTPUTS.md](../OUTPUTS.md#isotonic). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), and `features` must contain exactly one column.

#### The update

For target `t` and prior learned rows `(x_i, y_i, w_i)` with decay weights `d_i` (`1` without decay):

```math
\begin{aligned}
f_t &= \arg\min_f \sum_i w_i d_i \bigl(y_i - f(x_i)\bigr)^2 \quad \text{subject to } f \text{ non-decreasing in } x \\
f_t &\leftarrow \min\!\bigl(\max(f_t, y_{\min}),\; y_{\max}\bigr) \\
\text{pred} &= \text{linear interpolation of } f_t \text{ between the two nearest fitted } x \text{ values}
\end{aligned}
```

Tied feature values pool into one weighted mean first, and pool-adjacent-violators (PAV) merges neighboring monotone violations into weighted-mean blocks, backtracking whenever a merge violates preceding blocks to produce the unique least-squares optimum. Queries interpolate linearly between fitted knots like `numpy.interp`. Outside the observed feature range, predictions return null (`out_of_bounds="nan"`, default, tagged `not_identified`) or clamp to the nearest boundary (`"clip"`). A single distinct feature value predicts its constant mean everywhere.

**Local PAV repair avoids full refitting.** Because a block merge depends strictly on its constituent points, inserting a row leaves every untouched block valid. `isotonic` re-runs PAV only across the single block receiving the new row and merges outward with adjacent violating blocks (and performs the same local repair when a row exits a window). Runtime scales with touched block size rather than total distinct knots `m`. On a noisy trend (~`50` points per block at `m = 6,000`, arm64 macOS release, one target), local repair took `0.11 µs` (`100` knots), `0.45 µs` (`1,000`), and `2.2 µs` (`6,000`). Full refitting took `0.29`, `1.85`, and `10.9 µs`. Long flat regions form large blocks whose repair scales with that block's size, and inserting brand-new knots shifts higher knots.

Block values use compensated (Neumaier) sums recomputed from block points, breaking near-ties within a few ULPs via exact sums. Every merge therefore matches the exact offline PAV solution, reloaded states match live repaired fits bit for bit, and every knot value sits within rounding of the exact block mean.

**State bounds and rounding continuous inputs.** Each target stores either one weighted summary per distinct feature value (unbounded mode) or every active row sorted by feature and target (hard-window mode). Neither is fixed by spec settings, so memory checks `max_state_bytes` as rows arrive and stops on overflow naming the group. Because unrounded floating-point inputs generate unbounded distinct knots, pass a window (`window_rows` or `window_size`) or round continuous inputs beforehand—for example, `pl.col("score").round(3)` caps `[0, 1]` to at most `1,001` knots and matches scikit-learn on the rounded column. Exponential decay alone never evicts old knots—only a hard window does.

**Clock-origin decay scaling.** Decay stores each row's weight as `w / decay(t_i - t_0)` relative to a moving clock origin `t_0` (rebased every `128` half-lives). Uniform rescaling leaves isotonic regression invariant, so existing weights need no per-row touch.

**Reference parity.** scikit-learn runs scipy's PAV (which re-multiplies block means by weights at each merge), so the two agree within a few ULPs wherever merges occur and bit for bit without merges. We checked `isotonic` against exact rational-arithmetic PAV across `46,540` predictions spanning twenty setups (ties, decay, row/clock windows, zero weights, clock gaps, binary targets). Both stay within `2.1e-15` on unit-scale targets, and `isotonic` matches or beats scikit-learn's mean error in every mode (`5.7e-17` vs `9.8e-17` on continuous unwindowed inputs). Decayed weights use one `exp2` call on elapsed clock, matching scikit-learn given the same weights.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
