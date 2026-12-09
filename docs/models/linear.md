<!-- kind: reference -->
# Linear models

Eighteen models predict numeric targets. Fourteen regress targets on features (including monotone calibration via `isotonic`, kernel regression via `krls`, and tree splits via `hoeffding_tree_regressor`). Meanwhile `holt` tracks level, trend, and seasonality without features, `ar` and `sarima` model each target's own lags (with optional exogenous features), and `vector_ar` models multiple targets jointly on all targets' lags. Several models share parameters: Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| parameters | taken by | explained under |
|---|---|---|
| `ridge` | `ewridge` (scalar or list grid); `huber`, `quantile`, `expectile`, `glm`, `ar`, `krls`, and `vector_ar` (scalar). `rls` refuses `ridge` and takes `delta` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `solve_every`, `max_rows_between_solves` | `ewridge`, `lasso`, `huber`, `quantile`, `vector_ar` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) |
| `target_gaps` | `ewridge`, `lasso` | [`ewridge`'s docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) |
| `window_size` | `ewridge`, `lasso`, `ar`, `expectile`, `isotonic`, `krls`, `vector_ar` | [A hard window](../MODELS.md#a-hard-window), and [Forget rows past a window](../how-to/forget-rows-past-a-window.md) |
| `standardize` | `ewridge`, `huber`, `quantile`, and `ftrl` (off by default); `kalman`, `sgd`, and `pa` (on by default). `lasso` always standardizes. `rls`, `expectile`, and `glm` refuse `standardize` by name: `rls`'s prior (`delta`, `coef_prior`) lives in raw feature units so scale features before the bank; `expectile` and `glm` already scale `ridge` automatically by each feature's spread or mean square | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression), [`kalman`](#kalman--random-walk-β-dynamic-linear-model), and [`ftrl`](#ftrl--online-logistic-regression) |
| `coef_min`, `coef_max`, `coef_sum` | `ewridge` (and `rheon.gram.solve`), `sgd`, `pa` | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`sgd`](#sgd--stochastic-gradient-descent) |
| `constraints` | `ewridge`, `rls` (and `rheon.gram.solve`) | [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) and [`rls`](#rls--recursive-least-squares) |
| `weight` | every model, though `rls`, `kalman`, `sgd`, `pa`, `ftrl`, and `glm` interpret weights differently from a weighted mean | [Weights](../how-to/weight-rows.md) |

What `half_life` decays depends on the model (`hoeffding_tree_regressor` and `sarima` refuse `half_life` and weigh all learned rows equally):

| model | `half_life` decays |
|---|---|
| `ewridge` | running sums used to solve the regression |
| `lasso` | running sums, plus online selection error unless `select_half_life` is set |
| `rls` | decayed sums `A` and `b` |
| `kalman` | observation-noise estimate and feature standardization; `coef_half_life` controls coefficient drift |
| `huber`, `quantile` | per-target running sums and residual spread `σ` (or `huber_scale_half_life` when given for `huber`) |
| `sgd` | `weight_sum`, feature standardization moments, loss scales (using `huber_scale_half_life` for Huber when given), and AdaGrad sums, leaving coefficients untouched |
| `pa` | `weight_sum`, per-target weights, feature standardization moments, and margin spread, leaving coefficients untouched |
| `ftrl` | per-coordinate sums, leaving penalties untouched so shorter half-lives shrink more strongly |
| `glm` | each target's Gram `G`, leaving `ridge` untouched so early penalties fade and weight-0 rows never move coefficients |
| `expectile` | per-target asymmetric running sums |
| `holt` | level (trend decays at `trend_half_life`, defaulting to four times `half_life`) |
| `ar` | per-target running sums (lags count learned rows rather than clock time) |
| `isotonic` | per-row weights relative to a moving clock origin |
| `krls` | dictionary sums `S` and `c` in ALD mode (refused in sliding-window mode) |
| `vector_ar` | joint running sums for coefficients, tests, and bank tables (lags count learned rows) |

### `ewridge` — exponentially weighted ridge regression

*API:* [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge) — *Rust:* [`ewridge.rs`](../../crates/rheon-core/src/ewridge.rs) — *Outputs:* [fields](../OUTPUTS.md#ewridge)

Exponentially weighted ridge regression solved from running sums.

Start with `ewridge` for any numeric target. Because it keeps a [Gram](../GLOSSARY.md#fitting-a-model) (running sums of feature means and co-moments), a single spec fits grids of `ridge` penalties and `feature_sets` with only one extra solve per grid point. Switch to another linear model when the data require extra structure: [`kalman`](#kalman--random-walk-β-dynamic-linear-model) for drifting coefficients, [`huber`](#huber--robust-regression) for heavy outliers, [`quantile`](#quantile--robust-regression) for conditional quantiles, or [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for sparse coefficients. When per-row learning must stay `O(k)` for `k` features instead of `O(k²)`, use [`sgd`](#sgd--stochastic-gradient-descent) or [`pa`](#pa--passive-aggressive-regression).

Keyword arguments, defaults, and refusals are documented in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge), and emitted fields in [OUTPUTS.md](../OUTPUTS.md#ewridge). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Under the default `target_gaps="own_rows"`, `S_j`, `η_j`, and their weight `W_j` accumulate strictly over rows where `y_j` is non-null. Under `"pairwise"`, a single `S` weighted by `W` accumulates over every row, while `η_j`, `W_j`, and the feature means used to center the intercept stay restricted to `y_j`'s rows. Slopes then solve the centered system described under *Target gaps* in the docstring's Notes. `W` is the `weight_sum` reported on every row. The equations below show the default mode, with coefficients solved on the solve schedule:

```
W'   = λW + w                       weight_sum, over every row
W_j' = λW_j + w                     on the rows where y_j is present, λW_j on the others
S_j' = (λW_j·S_j + w·z zᵀ) / W_j'   η_j' = (λW_j·η_j + w·z·y_j) / W_j'
solve, ridge_scale="mean":  (S_j + ridge·D) β_j = η_j + ridge·D·β₀      D = I with a 0 at the intercept
solve, ridge_scale="sum":   (W_j·S_j + p·ridge·I) β_j = W_j·η_j + p·ridge·β₀
                            p the product of every decay so far, β₀ = coef_prior (0 by default)
solve, evidence=True:       maximize log marginal likelihood over (α, λ) on the centered, scaled Gram's eigenvalues;
                            pred_std = sqrt(1/α + zᵀ Σ z)
```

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

**Box bounds and fixed slope sums (`coef_min`, `coef_max`, `coef_sum`).** Passing slope bounds (`coef_min` and `coef_max`, as scalars or per-feature lists using `-inf`/`inf` for unbounded entries) or a fixed sum (`coef_sum`) solves a constrained ridge quadratic program in original feature units, even when `standardize=True`. A warm-started primal active-set solver runs on `ewridge`'s solve schedule and leaves the intercept unconstrained when `fit_intercept=True`. Setting `coef_min=0.0, coef_sum=1.0` fits simplex-constrained convex combinations directly.

Under box or sum constraints, `ewridge` keeps `min_weight` at `0` and gates readiness on the unconstrained `max_error_inflation` over the same moments. Because the constrained fit projects the unconstrained estimate onto a convex set containing the true coefficients (in the Gram's metric), its estimation error cannot exceed the unconstrained error. A bare row-per-unknown count says nothing about conditioning, whereas checking the unconstrained noise gate requires one `k × k` factorization per solve. A zero-variance feature takes the value in its box closest to `0` (or to `coef_prior` when set), and the remaining features satisfy `coef_sum` without it—matching how linear equality constraints drop constant columns. If the Hessian is singular (collinear features at `ridge = 0`), the solver starts from the projection of zero so `rheon.gram.solve` stays deterministic across Grams, incrementing `solve_failures`. Reaching the iteration cap increments `solve_failures` identically. Because active constraint sets depend on the data, `support_coef` is omitted, and `emit_se_coef`, `emit_robust_se`, `emit_error_inflation`, `emit_influence`, `feature_sets`, and `constraints` are refused.

**Hierarchical shrinkage (`prior_from`, `prior_weight`, `prior_include_intercept`, and column `coef_prior`).** Setting `prior_from="<parent>"` with a positive `prior_weight` shrinks a child `ewridge` spec toward a parent spec in the same `ModelBank` (for example, shrinking per-ticker models toward a sector or market model). Under `standardize=False`, the sum-scale normal equations add `prior_weight * D_prior * (β − β_parent)`, where `D_prior = I` when `prior_include_intercept=True` (the default) and `D_prior = diag(0, 1, ..., 1)` when `prior_include_intercept=False`. Because that penalty acts in raw feature units, a slope shifts from the parent toward the child once `W · var(x_i)` exceeds `prior_weight`. Thus `prior_weight` acts like a row count for unit-variance features, while a feature of spread `0.01` requires `10⁴` times as many rows. Under `standardize=True`, shrinkage acts on standardized coordinates `[β₀ + m·β, s∘β]`, making `prior_weight` act as a consistent row count in every unit. Zero-variance columns inherit the parent's slope directly. When a child group has little or zero weight `W`, it borrows smoothly from the parent and predicts from its first row. `min_weight` defaults to `0`, falling back to one row per unknown whenever the parent supplies no prior for a solve.

Within each chunk, the bank evaluates parent specs before children in topological order. Predictions on row `t` never see row `t`'s target from either spec, and after row `t` the child solves toward the parent's post-row-`t` coefficients on its own solve schedule. Parent and child must share identical `targets`, `features` (in the same order), and `fit_intercept`. The parent must fit linear coefficients on a single decay and ridge combination and cannot have a shorter `embargo` or looser `label_clock` than the child. Without a clock, an embargo counts rows per group, so a grouped child with an embargo must pair with a parent using the same `group`. Otherwise an ungrouped parent would release targets early and leak them into its coefficients. With formula targets over window operators, parent and child must share the same `group`, `clock`, and clock policy. On any row behind the parent's clock—such as a skipped stale row or a zero-weight row—the parent has already learned future targets, so the child ignores the parent prior on that row.

Passing a column name to `coef_prior="<col>"` with `prior_weight` reads a row-varying prior vector from a `List(Float64)` column instead of a parent spec. Each row's prior represents the prior *after* that row and may incorporate that row's target. Under `embargo`, `label_clock`, or a formula target, every held row retains its own prior until release rather than taking the releasing row's prior, preventing leakage before the target is known. Both `prior_from` and column `coef_prior` compose with `standardize=True`, `fit_intercept=False`, `ridge_scale`, `window_size`, linear `constraints`, and box/sum bounds (`coef_min`, `coef_max`, `coef_sum`), and incorporate the prior precision into `se_coef`, `error_inflation`, and `support_coef`. Both are refused alongside `feature_sets`.

**Conditioning limit on NIST reference datasets.** On NIST's hardest datasets solvable via normal equations in double precision, correlation condition numbers reach `2.7e6`, well inside `ewridge`'s conditioning ceiling. On `Filip` (a degree-10 polynomial conditioned at `1.5e16`), `ewridge` detects the rank loss and withholds the fit, whereas `rls` preserves `7` accurate digits by rotating the design instead of squaring it. See the docstring's Notes for the exact conditioning threshold and check.

### `rls` — recursive least squares

*API:* [`rheon.spec.rls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls) — *Rust:* [`rls.rs`](../../crates/rheon-core/src/rls.rs) — *Outputs:* [fields](../OUTPUTS.md#rls)

Square-root recursive least squares that updates the exact ridge solution on every row.

Use `rls` when coefficients must update on every single row or when feature designs are heavily collinear. It updates a Cholesky factor via rotations in `O(k²)` per row for `k` features, whereas `ewridge` solves a `k × k` system periodically. Its initial prior fades exponentially as rows arrive. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) on long streams where a feature can stay constant for extended periods (which causes RLS wind-up), and use [`huber`](#huber--robust-regression) with `ridge_scale="sum"` when you want sum-scale ridge regression with Huber robustness.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.rls), and output fields in [OUTPUTS.md](../OUTPUTS.md#rls). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`A` and `b_j` store decayed sums (rather than means) of `z zᵀ` and `y_j·z`, initialized at `A₀ = delta·I` (corresponding to the textbook prior `P₀ = I/delta`). Because `A` is a sum, row weights enter on the sum scale and larger weights overwhelm the prior sooner ([Weights](../how-to/weight-rows.md)). The engine maintains the Cholesky factor of `A` and folds each row in through Givens rotations (the square-root form):

```
A'   = λA + w·z zᵀ        b_j' = λb_j + w·y_j·z        β_j = A⁻¹ b_j
A₀   = delta·I            b_j₀ = delta·β₀_j             β₀_j = coef_prior (0 by default)
```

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

**Reference parity and numerical stability.** `rls` agrees with `ewridge(ridge_scale="sum")` solved on every row to better than `1e-9`. On unit-weighted row clocks, it agrees with padasip's `FilterRLS` (which updates `P` directly) to `1.6e-14` relative error. On NIST's `Filip` degree-10 polynomial (correlation condition number `1.5e16`), `rls` retains `7` accurate digits where `ewridge` withholds the fit, because Givens rotations update the triangular factor directly instead of squaring `zᵀz`.

### `lasso` — lasso path, its penalty chosen as it runs

*API:* [`rheon.spec.lasso`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso) — *Rust:* [`lasso.rs`](../../crates/rheon-core/src/lasso.rs) — *Outputs:* [fields](../OUTPUTS.md#lasso)

Online lasso and elastic-net regularization path with automatic per-row penalty selection.

Use `lasso` when you want sparse regression models where weak features drop to exact zero. Every penalty in `penalties` emits a prediction, and `penalty_selected_<t>` tracks whichever penalty has the lowest exponentially weighted out-of-sample squared error so far, reusing the same Gram. Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for dense ridge fits, and [`ftrl`](#ftrl--online-logistic-regression) for sparse logistic regression on `0/1` targets.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.lasso), and output fields in [OUTPUTS.md](../OUTPUTS.md#lasso). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`lasso` accumulates the same centered running sums as `ewridge`. On each scheduled solve, it runs warm-started coordinate descent across `penalties` on standardized moments: the first penalty starts from the previous solve, and each subsequent penalty starts from the previous penalty's solution. Let `C` be the feature correlation matrix, `s_i` the standard deviation of feature `i`, and `c_i = cov(x_i, y)/s_i`. Here `b_i = β_i·s_i` is the standardized slope, and `s_y` is the target spread (standard deviation with an intercept, or root mean square without one). Each coordinate pass steps every `i`:

```
ρ_i = c_i − Σ_{j≠i} C_ij b_j
b_i = soft(ρ_i, l·l1_ratio) / (C_ii + l·(1 − l1_ratio))      soft(v, t) = sign(v)·max(|v| − t, 0)
stop after a sweep that moves no b_i by tol·max(s_y, maxᵢ |c_i|) or more, or after max_iter sweeps
β_i = b_i / s_i         β_0 = ȳ − m·β         m the features' means, ȳ the target's
```

Without an intercept, moments are uncentered, features scale by root mean square, and no intercept is computed. Under `positive=True`, slope updates clamp at zero (`max(ρ_i − l·l1_ratio, 0)`) while leaving any intercept unconstrained.

#### Example

**Track an entire penalty path and read the online winner on every row.** Here 3 of 20 features drive the target, and the selected penalty recovers exactly those three nonzero slopes:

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

# Fit four decreasing penalties together and select the lowest-error penalty online.
las = rp.spec.lasso(
    "las", targets=["y"], features=names,
    half_life=float("inf"),                  # equal weight on every row
    penalties=[0.3, 0.1, 0.03, 0.01],        # warm-started path from strongest to weakest penalty
)
bank = rp.ModelBank([las])
out = pl.concat(bank.fit_predict_batches(pl.scan_parquet("wide.parquet")))   # stream output chunks
# Inspect the final selected penalty and its surviving nonzero slopes.
chosen = out["las"].struct.field("penalty_selected_y")[-1]
slopes = bank.coef().filter(pl.col("penalty") == chosen, pl.col("term") != "intercept")
kept = slopes.filter(pl.col("coef") != 0.0)
print(f"penalty in force at the last row: {chosen}")
print("planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0")
print(f"coefficients left nonzero: {kept.height} of {slopes.height}:",
      {r["term"]: round(r["coef"], 2) for r in kept.iter_rows(named=True)})
```

```text
penalty in force at the last row: 0.03
planted: x0 2.00, x1 -1.50, x2 1.00, the other 17 0
coefficients left nonzero: 3 of 20: {'x0': 1.97, 'x1': -1.44, 'x2': 0.99}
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

Use `kalman` when individual coefficients drift at their own speeds—faster than a single exponential half-life can track—or when unsupported coefficients should revert toward zero (`revert_half_life`). Use [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for coefficients that stay steady over a half-life, and [`rls`](#rls--recursive-least-squares) for exact least squares with a fading prior.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.kalman), and output fields in [OUTPUTS.md](../OUTPUTS.md#kalman). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes). Here `half_life` decays the observation-noise estimate and feature standardization, while `coef_half_life` governs how quickly each coefficient can drift.

**Multi-horizon predictions (`forecast_spans`).** Setting `forecast_spans` emits predictions at each clock horizon `Δ` ahead of the current row, holding the current row's features fixed with no intervening observations. `forecast_<h>_<t>` gives the expected prediction, `forecast_sum_<h>_<t>` gives its integral over `[0, Δ]`, and `forecast_var_<h>_<t>` gives its variance after propagating the posterior covariance across `Δ` plus elapsed drift since the previous observation. At `Δ = 0`, `forecast_<h>_<t>` equals `pred_<t>`. Under a plain random walk, predictions stay flat with `Δ` while variance grows. With `revert_half_life`, predictions decay toward zero while variance widens. Against `filterpy` on identical unstandardized rows with known observation noise, all three fields match to `1.4e-15`.

#### The update

For each target `j`, `β_j` holds the coefficients and `R_j·P_j` their posterior covariance. `P_j` is stored in units of the observation noise `R_j` (or fixed `obs_var` when supplied). `R_j` tracks the exponentially weighted mean of each row's normalized squared innovation (`e² / v`, counting one per row) so the predictive variance `R_j·v` stays calibrated across varying leverage and row weights. Let `z̃` denote `z` standardized by prior running means `m` and standard deviations `s`, i.e., `[1, (x − m)/s]` (or `x/r` using root mean square `r` without an intercept), or raw `z` under `standardize=False`. Let `d` be the capped clock step (at `gap_cap`), `κ_i` be coefficient `i`'s `revert_half_life`, and `Q` be the process noise in `P_j`'s units—`(ln 2/h_i)²` from `coef_half_life` `h_i`, or `q_i/R_j` from `q`:

```
β_j ← Φβ_j     P_j ← ΦP_jΦ        Φ = diag(2^(−d/κ_i))        the reversion, every row
D_j ← D_j + d                                                the clock since y_j was last observed
P_j ← P_j + Q·D_j²,  D_j ← 0                                 the drift, on a row that observes y_j
v   = z̃ᵀP_j z̃ + 1/w                 the innovation's variance
K   = P_j z̃ / v                     the gain
β_j ← β_j + K(y_j − z̃ᵀβ_j)          P_j ← P_j − K z̃ᵀP_j
```

A row's weight `w` scales observation precision so its observation variance is `R_j / w`. For a reverting coefficient across gap `D`, drift uses `Q_i·g_i(D)²` in place of `Q_i·D²`, where `g_i(D) = (1 − 2^(−D/κ_i))/θ_i` and `θ_i = ln 2/κ_i`. That matches `Q_i·D²` for short gaps and saturates at `Q_i/θ_i²`, keeping uncertainty bounded across long runs of null targets. See the docstring's update equation for the absolute-covariance form used when `obs_var` is fixed.

The final covariance subtraction cancels two values of size `P_j` to form the smaller posterior, incurring rounding error around `u·p0` (where `u` is machine unit roundoff). At `p0 = 1e12`, standard covariance updates lose precision to the fourth decimal place. Setting `covariance_form = "square_root"` stores `P_j` as an upper-triangular factor `P_j = C Cᵀ` and updates `C` column by column via Carlson's algorithm (`f = Cᵀz̃`, `a_0 = 1/w`, `a_j = a_{j−1} + f_j²`):

```
C_j ← √(a_{j−1}/a_j)·C_j − f_j/√(a_{j−1}a_j) · Σ_{i<j} C_i f_i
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

State transition `β⁻ = Φβ`, `P⁻ = ΦPΦ + Q·g(D)²` stays identical under nonlinear observations. `P` is kept on the absolute `η` scale with explicit `q` and per-slope prior `p0`. The intercept prior is diffuse: the first target observation `y` initializes `η = g(μ₀)` with variance `φ V(μ₀) / (w m²)`. Here `μ₀` equals `y` inside the link domain, or the Jeffreys posterior mean `1/(2w)` (for zero counts) or `(wy + ½)/(w + 1)` (for `0` or `1` binomial targets). `coef_half_life`, `share_p`, `forecast_spans`, and `covariance_form = "square_root"` are refused under nonlinear filters. Use `dispersion` to set the fixed scale `φ > 0` on non-Gaussian families (where `obs_var` is refused).

- **EKF (`filter = "ekf"`):** Each row depends on `β` only through `η = z̃ᵀβ`, so the posterior mode lies along `P⁻z̃`. It minimizes `min_δ δ²/(2v) + w d(y, g⁻¹(η̃ + δ))/(2φ)` (`v = z̃ᵀP⁻z̃`, unit deviance `d`). Newton steps on observed curvature (falling back to Fisher scoring when non-positive) converge from `δ = 0` to machine precision via backtracking line search inside the link domain—yielding the iterated EKF posterior. Its first Fisher step matches plain EKF: `δ = v m (y − μ̃) / s`, `s = m² v + φ V(μ̃) / w`, `m = dμ/dη`. At the mode, `β ← β⁻ + (δ / v) P⁻z̃` and `P ← P⁻ − s K Kᵀ` with `K = (m / s) P⁻z̃` (`O(k²)` per row, `O(1)` per iteration). For `"log"` and `"logit"`, `η` clips to `±30`. Without iterating, a single linearized step sent mean-50 counts to `4.4e10` on the first prediction and pushed `"inverse"` links into `η ≤ 0`, halting learning permanently.
- **UKF (`filter = "ukf"`):** Propagates sigma points through `g⁻¹(clip(·))` to compute predicted mean `ζ̄`, innovation variance `s`, and cross-covariance `C`. It then sets `β ← β⁻ + K(y − ζ̄)` and `P ← P⁻ − s K Kᵀ` (`K = C / s`). `ukf_noise = "expected"` (default) uses `φ Σ Wm_i V(ζ_i) / w`, while `"plugin"` uses `φ V(g⁻¹(η̃)) / w`.
  - `ukf_rule = "scalar_index"` (default) applies the 3-point Gauss-Hermite rule (`0, ±√3·s`, weights `2/3, 1/6, 1/6`) directly along `η ~ N(z̃ᵀβ⁻, z̃ᵀP⁻z̃)` in `O(k²)` with 3 link evaluations per row. It is feature-order invariant and beat the full rule against the exact posterior on 8 of 9 `k = 2` grid settings and 7 of 9 static MAP settings.
  - `ukf_rule = "merwe"` builds `2k + 1` Wan and van der Merwe scaled sigma points via Cholesky in `O(k³)` with defaults `ukf_alpha = 1`, `ukf_beta = 2`, `ukf_kappa = 0`. Using `ukf_alpha = 1` keeps the center weight at `0` rather than `−10⁶` at `ukf_alpha = 1e-3`.
- **Domain and stability guards:** A UKF row falls back cleanly to iterated EKF (without artificial jitter) whenever Cholesky fails on `P⁻` or a sigma point hits `η ≤ 0` under `"inverse"` or `"power"`. It falls back identically if the UKF posterior index lacks a valid mean or lowers observation likelihood relative to the prior. Both `"inverse"` and `"power"` require `fit_intercept = True`. Rows with non-positive prior index withhold their prediction (`withheld_reason` `not_identified`) while still stepping the filter from the observation's own index.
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

```
G_n = P_n Fᵀ (P⁻_{n+1})⁻¹
m ← β_n + G_n (m − β⁻_{n+1})          from m = β_t
V ← P_n + G_n (V − P⁻_{n+1}) G_nᵀ     from V = P_t
```

Each backward step uses only observation `n`'s filtered pair and the smoothed pair at `n + 1`, so `L` steps yield the exact smoother for `t − L` given observations through `t`. Gains are computed once per arrival from the next observation's prior, and the backward pass runs only on emitting rows. State holds `L` gain matrices of `k²` entries per covariance (`k` coefficients), validated upfront against `max_state_bytes` (`256 KB` per group by default).

Smoothed estimates never feed back into filtering, so live predictions match the plain filter bit for bit. Each smoothed output is written on the row that *completes* the lag (tagged with `smoothed_for_<t>`) rather than on the historical row itself, preventing accidental look-ahead leakage. If fed as a target for the earlier row, attach an `embargo` at least as wide as the lag span on the downstream spec. When the spec itself uses `embargo` or a formula target, one arriving row can release zero, one, or multiple held rows. In that mode, `smoothed_coef` and `smoothed_se_coef` become `List(List(Float64))` and `smoothed_for_<t>` becomes `List(<clock>)`, holding one entry per emitting release in release order (or null when none emit). `smooth_lag` is refused under `covariance_form = "square_root"`. Whenever the filter resets continuity (covariance re-sizing, rejected coordinate change, or failed factorization), smoothing stops at the break so earlier observations smooth strictly up to that boundary. Retrieve the final `L` unfinished observations at end of stream via [`bank.smoothed_tail()`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.smoothed_tail).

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
row 2010: truth 3, kalman 1.56, ewridge 1.09
row 2050: truth 3, kalman 2.76, ewridge 1.45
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

Use `huber` instead of [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) when heavy outliers would pull ordinary least squares off course. Use [`quantile`](#quantile--robust-regression) for conditional medians or tail quantiles, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="huber"` when `O(k)` per-row updates are required instead of `O(k²)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.huber), and output fields in [OUTPUTS.md](../OUTPUTS.md#huber). Unlike `ewridge`, `huber` accepts `ridge=` as a single scalar only (never a list). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `e` be the out-of-sample residual against the pre-row fit, `δ` be `huber_delta`, and `σ` be the pre-row residual scale. By default, `σ` is the MAD (exponentially weighted median of `|e|` divided by `Φ⁻¹(3/4) = 0.6745`). Each row enters [`ewridge`'s](#ewridge--exponentially-weighted-ridge-regression) running sums `S_j`, `η_j`, and `W_j` with its weight reduced by its residual, and `β_j` solves on `ewridge`'s schedule:

```
w_r = w · min(1, δσ / |e|)           the row's Huber weight; w itself until σ is above 0
S_j, η_j, W_j:  ewridge's update equations, at weight w_r in place of w
solve, ridge_scale="mean":  (S_j + ridge·D) β_j = η_j          D = I with a 0 at the intercept
solve, ridge_scale="sum":   (W_j·S_j + p·ridge·I) β_j = W_j·η_j
                            W_j after the Huber weights, and the intercept penalized too
```

Symbols `z`, `w`, `S_j`, and `η_j` match the [notation table](../MODELS.md#models), `W_j` is the Huber-weighted sum behind `S_j` and `η_j`, and `p` is the cumulative decay product.

Because robust weights differ per target, `huber` maintains separate running sums per target rather than sharing one Gram across targets. The `norm` parameter switches from Huber's monotone weight (`"huber"`) to any of four redescending M-estimator norms matching `statsmodels.robust.norms`: `"tukey"` (biweight, default `huber_delta=4.685`), `"andrews"` (wave, `1.339`), `"hampel"` (three-part, `2.0`), or `"ramsay"` (exponential, `0.3`). Both `weight_sum` and the per-target weight checked by `min_weight` track raw weights `w`. Once a target reaches `huber_refit_rows` learned rows, those initial rows are refit once to convergence and online learning continues from that solution. See *The refit of the first rows* and *The scale* in the docstring's Notes for full details.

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
- [`rls`](#rls--recursive-least-squares): reproduced within `1e-9` by `huber` with `ridge_scale="sum"`, `huber_delta=inf`, `solve_every=0`, and `ridge` equal to `rls`'s `delta`.
- [Run algorithm H over one Gram](../how-to/fit-a-ridge-from-a-gram.md#run-algorithm-h-over-one-gram): exact offline Huber regression from a shared Gram in two passes per iteration.
- [Bound a run's memory](../how-to/bound-memory.md#bound-the-rows-a-refit-holds): capping cross-group refit memory via `refit_budget`.
- [Reproduce an earlier version's fit](../how-to/reproduce-an-earlier-versions-fit.md): disabling the initial refit with `huber_refit_rows=0`.

#### Notes

See [The robust scale and the refit of the first rows](../explanation/robust-scale.md) for why residual scaling must be robust, 40-seed refit benchmarks, and the trade-off during abrupt level shifts.

**Initial refit sizing and iteration cap.** The refit executes once, and subsequent per-row throughput stays within `2%` of normal speed. By default, `huber_refit_rows` scales at `10` rows per feature above `50` and disables itself above `100` features (where one target's buffer would exceed `0.8 MB`), though an explicit count works at any width. Passing a count smaller than the number of coefficients (such as `200` rows at `1,000` features) leaves the problem ridge-dominated and hits the `200`-pass iteration cap (~`9 s` once, logged in `solve_failures`). Although a `50`-pass cap would take ~`2 s` there, `200` passes is needed for heavy one-sided contamination. Across `3,000` streams (`50`–`500` rows, up to `45%` one-sided shifts), `50` passes hit the cap on `127` streams for `huber` versus `8` at `200` passes (slowest: `428` passes). For `sgd(loss="huber")`, those counts were `149` and `9` (all nine above `39%` contamination).

**Reference parity.** One-pass `huber` matches a NumPy reference of its exact recursion within `1e-12` of `1 + |pred|` (max observed `1.9e-15`), and its initial refit matches statsmodels' `RLM` within `1e-5`. With `huber_delta=inf`, `ridge_scale="sum"`, and solving every row, it matches `rls` (`delta=ridge`) within `1e-9`. Against a full-stream offline objective such as scikit-learn's `HuberRegressor`, online `huber` lands close rather than exact for two structural reasons:

| reason | applies to |
|---|---|
| each row's Huber weight is computed from the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted median (exact over buffered residuals before refit, sketch-estimated afterward or without refit) rather than the offline median of final residuals | every row (or root mean square under `"rms"`) |

### `quantile` — robust regression

*API:* [`rheon.spec.quantile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile) — *Rust:* [`robust.rs`](../../crates/rheon-core/src/robust.rs) — *Outputs:* [fields](../OUTPUTS.md#quantile)

Exponentially weighted quantile regression targeting the conditional `quantile` level of each target.

Use `quantile` for a conditional median immune to extreme targets, or for conditional tails such as the `0.9` quantile of returns where a conditional mean misses tail behavior. Use [`huber`](#huber--robust-regression) for a robust mean, and [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"` when `O(k)` per-row updates are required instead of `O(k²)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.quantile), and output fields in [OUTPUTS.md](../OUTPUTS.md#quantile). `quantile` accepts a scalar `ridge=` (refusing lists) and refuses `feature_sets` because out-of-band rows step through one per-target system. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`quantile` takes one out-of-sample Newton step per row on the check loss smoothed over a uniform kernel of half-width `h`, linearized around the pre-row fit. Let `e` be the residual, `τ` be `quantile`, and `σ` be the target's MAD residual scale (`|e|` median divided by `Φ⁻¹(3/4) = 0.6745`). Here `k` is the coefficient count, `n` is the decayed present-row count (1 per present row), `A` is the factorized in-band system, and `u` is the deviation from band feature means. Symbols `z`, `w`, `S_j`, and `η_j` follow the [notation table](../MODELS.md#models):

```
ψ_τ(e) = τ − 1{e < 0}
h      = σ · max(quantile_eps, (k/n)^(2/5))      the band's half-width
|e| <  h:  a least-squares row (ewridge's update equations for S_j and η_j), with target  y + 2h(τ − ½)
|e| ≥  h:  nothing to S_j;  w · 2h · ψ_τ(e) · z  into η_j, over the band's weight,
           capped at  |e| / (1 + uᵀA⁻¹u)
```

The leverage cap ensures no single row moves its own prediction past its target residual. Rows fall back to plain least squares until `σ > 0` and while out-of-sample predictive variance `σ²(1/n + (k − 1)/(n − k − 1))` exceeds `σ²` (roughly two rows per coefficient). Like `huber`, `quantile` stores per-target running sums and runs a one-time exact refit once a target reaches `quantile_refit_rows` learned rows. See *Warm-up and rebuilding*, *The band*, and *The refit of the first rows* in the docstring's Notes.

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
found: intercept 2.31, slope 1.99
```

Beyond its narrow band, median regression reads only the sign of each residual, so outliers exert no extra pull. In [`huber`'s example](#huber--robust-regression), `quantile(quantile=0.5)` estimates slope `2.03` against a true `2` where `ewridge` is pulled to `2.89`.

#### See also

Related models:

- [`huber`](#huber--robust-regression): robust conditional mean sharing the same MAD scale sketch.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): ordinary least squares on identical running sums.
- [`sgd`](#sgd--stochastic-gradient-descent) with `loss="quantile"`: `O(k)` per-row quantile gradient steps.

#### Notes

See [The refit of the first rows](../explanation/robust-scale.md#the-refit-of-the-first-rows) for 50-stream benchmarks comparing `quantile`'s refit against statsmodels' `QuantReg`. Refit buffer sizing, default row count, and `refit_budget` behave identically to [`huber`](#huber--robust-regression).

**Reference parity.** One-pass `quantile` matches a NumPy reference of its recursion within `1e-9` of `1 + |pred|`. Against full-stream offline `QuantReg`, online `quantile` lands close rather than exact for three reasons:

| reason | applies to |
|---|---|
| each row is linearized around the pre-row fit | every row after the refit, or every row when the refit is disabled or skipped |
| `σ` is an exponentially weighted median (exact before refit, sketch-estimated afterward or without refit) rather than the offline median of final residuals | every row |
| the check loss is kernel-smoothed across the band `[-h, h]` | every row |

See *Why a Newton step* and *The scale* in the docstring's Notes for skewed-noise comparisons against `QuantReg` and MAD versus RMS scaling.

### `expectile` — expectile regression

*API:* [`rheon.spec.expectile`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile) — *Rust:* [`expectile.rs`](../../crates/rheon-core/src/expectile.rs) — *Outputs:* [fields](../OUTPUTS.md#expectile)

Asymmetric least-squares expectile regression that weights positive residuals by `tau` and non-positive residuals by `1 - tau`.

Use `expectile` when a conditional tail summary should reflect *how far* observations fall into the tail rather than only their count—for instance, the `0.9` expectile of losses, latency, or demand. At `expectile=0.5`, the objective equals ordinary least squares. Use [`quantile`](#quantile--robust-regression) when you want a rank-based tail that extreme values cannot pull.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.expectile), and output fields in [OUTPUTS.md](../OUTPUTS.md#expectile). Because each expectile level assigns different asymmetric weights to every row, two levels share no running sums, so each spec fits one level. Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `a(r)` equal `tau` when `r > 0` and `1 - tau` when `r ≤ 0`, with `x`, `y`, `w`, and `λ` as in the [notation table](../MODELS.md#models). Per target, `expectile` stores asymmetrically weighted `m`, `C`, `ȳ`, `c`, and total weight `S` beside raw-weighted `W`, feature means `μ`, and feature variances `s`:

```
pred = β₀ + xᵀβ_s             r = y − pred       (before the update)
a    = a(r), or ½ before the target's first fit
S    = λ S + w a              f = w a / S
W    = λ W + w                g = w / W
d    = x − m                  e = y − ȳ
m    = m + f d                ȳ = ȳ + f e
C    = (1 − f)(C + f d dᵀ)    c = (1 − f)(c + f d e)
s    = (1 − g)(s + g (x − μ)²)          μ = μ + g (x − μ)
β_s  = (C + ridge (W / S) diag(s))⁻¹ c        β₀ = ȳ − mᵀβ_s
```

`ridge` scales each slope penalty by `W` times that feature's variance while sparing the intercept, acting as `ridge` pseudo-rows in every feature's own units so `x`, `1000·x`, and `x + 10⁴` yield identical predictions. Feature spread `s` uses raw weights regardless of residual sign, matching the exact refit so online learning stays aligned immediately afterward. The default `ridge=1e-6` makes every solve well-defined from row one. Setting `ridge=0` targets the exact unpenalized loss and waits for one row per coefficient. Centered moments preserve numerical accuracy even when feature means dwarf their spreads.

Because one row's step cannot flip its own residual sign, one solve per row suffices—except that online sums cannot retroactively flip earlier rows' signs after coefficients shift. Each target therefore runs a one-time exact refit on its initial rows and rebuilds its running sums with those exact sign assignments. By default (when `refit_rows`, `refit_span`, and windows are unset), the buffer doubles from `max(16, 2 k)` rows up to the remaining share of `max_state_bytes` without a hard feature-count cutoff. It commits once the exact refit satisfies `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32`). Both checks use asymmetric weights `w a` so tail levels wait for enough heavy-side rows. It commits early if decayed weight from the previous check has fallen to at most `7.5%`, or upon reaching the byte cap. Intermediate checks install their exact refit while waiting. At `expectile = 0.5`, one-pass sums are already exact least squares, so the default refit stays off. Each group reserves `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults). Setting `refit_rows` fixes an exact count, while `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the clock (enforcing `max_state_bytes` as rows arrive). Passing `window_rows` or `window_size` instead refits all rows inside the active window exactly on every row, iterating weighted least squares (with step halving if loss rises) until no residual sign changes.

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

**State bounds.** Running sums store `k(k+1)/2 + 2k + 4` numbers per target for `k` coefficients. Fixed refit buffers store `refit_rows · (features + 2)` numbers per target until refit, and `window_rows` stores `8 (features + targets + 1) + targets` bytes per row. Both validate upfront against `max_state_bytes` (`256 KB` default, `64 MiB` max). Clock windows (`window_size`) check `max_state_bytes` dynamically as rows arrive, issuing one warning per group at half capacity and refusing the chunk at the cap with the group name and byte count.

**Zero-weight rows.** Rows with weight `0` receive predictions without entering any clock step, window, or `weight_sum`. The next positive-weight row decays directly from the previous counted row.

### `sgd` — stochastic gradient descent

*API:* [`rheon.spec.sgd`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd) — *Rust:* [`sgd.rs`](../../crates/rheon-core/src/sgd.rs) — *Outputs:* [fields](../OUTPUTS.md#sgd)

Online stochastic gradient descent taking one gradient step per row across six loss functions.

Use `sgd` when per-row learning must stay `O(k)` for `k` features without solving linear systems. With `loss="poisson"`, it fits count targets in `O(k)` per row (compared to `O(k³)` Newton steps in [`glm`](#glm--generalized-linear-models-poisson-gamma-binomial-tweedie)), and it supports slope bounds and sum constraints (`coef_min`, `coef_max`, `coef_sum`) for problems like portfolio weights. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact `O(k²)` ridge regression, [`huber`](#huber--robust-regression) or [`quantile`](#quantile--robust-regression) for moment-based robust or quantile regression, and [`pa`](#pa--passive-aggressive-regression) when you want closed-form steps with no learning rate.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sgd), and output fields in [OUTPUTS.md](../OUTPUTS.md#sgd). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `p` be the pre-row prediction, `h` the inverse link, `d` the loss derivative with respect to `eta`, `lrᵢ` the step size for coefficient `i`, and `Gᵢ` AdaGrad's decayed sum of squared gradients. Under `standardize=False` (`z = [1, x]` in raw caller units), each row takes:

```
eta = zᵀβ        p = h(eta)        d = dL/d eta
g₀ = d·w         gᵢ = d·zᵢ·w + l2·βᵢ     each clipped to ±clip_gradient·u; the intercept takes no l2
βᵢ -= lrᵢ·gᵢ     lrᵢ = learning_rate                           schedule="constant"
                     = learning_rate/(1 + λ·W)^power           schedule="inv_scaling"
                     = learning_rate/(√Gᵢ + 1e-8·u)            schedule="adagrad"
                     = 1 / (α·(t₀ + t))                        schedule="optimal" (α = l1 + l2 > 0)
```

With `l1 > 0`, `sgd` applies Tsuruoka et al.'s cumulative L1 penalty alongside `l2` (matching scikit-learn's `SGDRegressor(penalty="l1"/"elasticnet")`). With `invariant=True` (squared loss on non-AdaGrad schedules), each row takes Karampatziakis and Langford's importance-weight-invariant step `−expm1(−lr·w·‖z‖²) / ‖z‖²`. With `average=True`, predictions use a decay-weighted Polyak-Ruppert running average of the live iterates.

Because `λ·W` is the pre-row weight decayed to the current clock and `Gᵢ` decays by `λ` identically, an intervening zero-weight row leaves subsequent learning rates unchanged.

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

Under the default `standardize=True`, steps operate on standardized features `z̃ᵢ = (xᵢ − mᵢ)/sᵢ` (or uncentered `z̃ᵢ = xᵢ/sᵢ` using root mean square `sᵢ` without an intercept). The ridge term reads `l2·sᵢ·βᵢ`, so `gᵢ` equals `d·z̃ᵢ·w + l2·sᵢ·βᵢ`. Once standardization warms up, each step maps directly into raw caller coordinates:

```
βᵢ -= lrᵢ·gᵢ / sᵢ        β₀ -= lr₀·g₀ − Σᵢ mᵢ·lrᵢ·gᵢ / sᵢ
```

For identity-link losses with an intercept, early rows step the intercept via a running mean instead of a raw gradient step. Letting `W_y` be the target's cumulative undecayed learned weight (including the current row), `a = w/W_y`, and `n` be Kish's effective count:

```
squared, huber:                  β₀ += −a·d        while a is above the row's rate, or n ≤ 22
                                                   (under schedule="adagrad", only while n ≤ 22)
quantile, epsilon_insensitive:   β₀ += a·(y − p)   while n ≤ 22
```

See *The target's level* in the docstring's Notes for details and benchmarks.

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

**Automatic per-row step-size cap prevents single-row overshoot.** A gradient step multiplies the row's residual by `1 − q`, where `q = lr·(w·c·|z|² + l2)` and `c` is the loss curvature. Crossing `q = 1` overshoots the target, and crossing `2` moves farther from it than before. Whenever `q > 1`, `sgd` caps that row's rate to `1 / (w·c·|z|² + l2)` (normalized least mean squares) while leaving all other rows bit-identical. Constant rates past the uncapped stability threshold (`0.261` across five standardized features) now converge cleanly instead of diverging. The cap guards single-row spikes identically. When a feature sat constant for `3,000` rows before jumping to `z = 35.5` at half-life `1,000`, uncapped SGD spiked its slope to `11.8` (true slope `1`), while the cap held it within `1.21`. Legacy saved states predating this cap continue using their original check, emitting `unstable_rate` while gains exceed the stability bound. See *The step's cap* in the docstring's Notes.

**Default standardization keeps one learning rate usable across heterogeneous feature scales.** Without it, features 100× wider push the default learning rate past its stability ceiling and throttle every step to normalized LMS speed. Once every feature's variance reaches relative standard error `0.3` (row `24` at earliest, later for heavy-tailed features), coefficients stay in raw caller units so ongoing scaler movement does not shift predictions. At `half_life=10` (true slope `2`), storing coefficients in moving standardized coordinates drifted the slope to `3.03` (R² `0.978`), whereas storing them in caller units held it at `2.02`.

**Huber refit, quantile convergence, and squared-loss parity.** Initial refitting brings `sgd(loss="huber")` close to statsmodels' `RLM`. See [The refit of the first rows](../explanation/robust-scale.md#the-refit-of-the-first-rows) for 40-seed comparisons alongside `huber`. Under `loss="quantile"` with `schedule="inv_scaling"`, 100,000 rows of skewed noise land within `0.022` (median) and `0.027` (`0.9` quantile) of `QuantReg` (where least squares sits `0.3` and `1.3` away). Under squared loss with `standardize` and no intercept, `sgd` finishes within `0.05` of NumPy least squares over `20,000` rows, and reported coefficients reproduce predictions to `1e-13`.

### `pa` — passive-aggressive regression

*API:* [`rheon.spec.pa`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa) — *Rust:* [`pa.rs`](../../crates/rheon-core/src/pa.rs) — *Outputs:* [fields](../OUTPUTS.md#pa)

Passive-aggressive regression taking the smallest coefficient step needed to pull each row inside an error margin.

Use `pa` for `O(k)` per-row updates without tuning a learning rate. Use [`sgd`](#sgd--stochastic-gradient-descent) when you need other losses or an explicit learning-rate schedule, and [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for exact moment-based ridge regression.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.pa), and output fields in [OUTPUTS.md](../OUTPUTS.md#pa). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each row requires the fit to land within `eps·s_y` of `y`, where `s_y` is the target's exponentially weighted standard deviation (matching `sgd`'s epsilon-insensitive tube). Letting `p` be the prediction and `z = [1, x]` under `standardize=False`, the update follows the chosen `mode`:

```
loss = max(0, |y − p| − eps·s_y)      q = ‖z‖²
pa    τ = loss / q          pa1  τ = min(c, loss/q)      pa2  τ = loss / (q + 1/(2c))
β    += min(w, 1) · τ · sign(y − p) · z
```

Under the default `standardize=True`, `sgd`'s scaler forms standardized vector `z̃` in place of `z`. After scaler warm-up, coefficients remain in caller units and each step maps back using the row's running means `mᵢ` and standard deviations `sᵢ`:

```
step  = min(w, 1)·τ·sign(y − p)
βᵢ   += step·z̃ᵢ / sᵢ        β₀ += step − Σᵢ mᵢ·step·z̃ᵢ / sᵢ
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

Use `ftrl` for `0/1` targets or high-dimensional sparse regression updated in `O(k)` per row. FTRL-Proximal (McMahan et al. 2013) drives weak coefficients to exact zero via `l1` while adapting per-feature step sizes to gradient history. Use [`lasso`](#lasso--lasso-path-its-penalty-chosen-as-it-runs) for a mean-scale L1 penalty that stays invariant to sample size, and [`sgd`](#sgd--stochastic-gradient-descent) for other loss functions.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ftrl), and output fields in [OUTPUTS.md](../OUTPUTS.md#ftrl). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Let `β` be the coefficient vector, `zz`, `n`, and `d` be per-coordinate sums, and `λ_t` be the decay since the target's previous learned row (equal to `λ` when every row has a positive-weight target). Parameters `alpha`, `beta`, `l1`, and `l2` control step rate and regularization:

```
β_i  = 0 if |zz_i| ≤ l1 else −(zz_i − sign(zz_i)·l1) / (beta/alpha + d_i + l2)
p    = sigmoid(zᵀβ)                  zᵀβ itself under loss="squared"
zz_i ← λ_t·zz_i    n_i ← λ_t·n_i    d_i ← λ_t·d_i    on a row the target is learned from
g_i  = (p − y)·z_i·w      s_i = (√(n_i + g_i²) − √n_i)/alpha
zz_i += g_i − s_i·β_i      n_i += g_i²      d_i += s_i
```

With decay off, `d_i` collapses to `√n_i/alpha`, yielding `(beta + √n_i)/alpha + l2` in the denominator—the exact closed form of river's `FTRLProximal`.

Under `standardize=True`, updates run on features standardized by their running moments (including the admitted row, matching `sgd`), so `l1` thresholds evidence in units of each feature's spread rather than raw units. Internal state stays standardized, while `coef` maps back into raw feature units using current moments.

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

**Reference parity.** With decay off, `ftrl` matches river's `FTRLProximal` row by row to `1e-12`, and matches Vowpal Wabbit's `--ftrl` within single precision.

### `glm` — generalized linear models: Poisson, Gamma, binomial, Tweedie

*API:* [`rheon.spec.glm`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm) — *Rust:* [`glm.rs`](../../crates/rheon-core/src/glm.rs) — *Outputs:* [fields](../OUTPUTS.md#glm)

Online generalized linear models updated via one Fisher-scoring (IRLS) Newton step per row.

Use `glm` when target variance scales with the mean or targets are bounded. Supported families cover counts (`family="poisson"`), strictly positive prices or durations (`"gamma"`), `0/1` or proportional targets (`"binomial"`), and zero-inflated non-negative totals (`"tweedie"`). Predictions return on the target's natural scale. Each row takes `O(k³)` per target for `k` coefficients (one Cholesky factorization). Use [`sgd`](#sgd--stochastic-gradient-descent) (`loss="poisson"` or `"logistic"`) for `O(k)` gradient steps on the same likelihood.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.glm), and output fields in [OUTPUTS.md](../OUTPUTS.md#glm). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

Each target maintains a weighted Gram `G` and coefficient vector `β`. With pre-row linear index `η = zᵀβ`, mean `μ = g⁻¹(η)` through link `g`, variance function `V`, and diagonal penalty `P`:

```
W  = 1 / (g'(μ)² V(μ))          z̃ = η + (y − μ) g'(μ)
G  = λ·G + w·W·z zᵀ
β += (G + P)⁻¹ · w·W·(z̃ − η)·z
```

`P` equals `0` on the intercept and `R·sᵢ` on slope `i`, where `R` is `ridge` and `sᵢ` is feature `i`'s decayed mean square. That represents `R` pseudo-rows in natural units so `x` and `1000·x` predict identically. Leaving the intercept unpenalized matches glum and scikit-learn (penalizing it biases a `0.1%` event rate upward by `1.6×` even at `10,000` rows). The score `w·W·(z̃ − η)` simplifies analytically (`w·(y − μ)` for Poisson and binomial). `pred` emits `μ` before learning. Without decay, this recursion acts as online penalized IRLS with working weights `W` evaluated at pre-row fits, tracking statsmodels' `GLM` with `freq_weights`. Freezing working weights introduces an asymptotic drift of roughly `k·ln(n/n₀)/(2·μ̄·n)`—corrected for Poisson and binomial by a second-order term (see Notes)—plus an early-row bias removed by initial refitting. Supported links are canonical plus log: `"log"` (Poisson), `"log"` and `"inverse"` (Gamma), `"logit"` (binomial), and `"log"` and power `μ^(1 − p)` (Tweedie).

**Exact per-row deviance minimization for inverse and power links.** `"inverse"` and `"power"` links require `η > 0`. On an extreme target (such as a Gamma observation `1000` times its mean), a plain Fisher step can push `β` into `η ≤ 0` and halt learning. After the initial refit, each row minimizes its exact penalized deviance—`w·d(y, μ) / 2` plus `(b − β)ᵀ(G + P)(b − β) / 2`. Including `R` on the intercept in `P` anchors the prior fit. Set `A = (G + P)⁻¹` and `q = zᵀA z`. The new linear index then moves to the unique positive root `u > 0` of `u − η + (w·q / (p − 1))·(y − u^(−1/(p − 1)))` (`p = 2` for Gamma):

```
β += ((u − η) / q) · A·z
G  = λ·G + w·min(W(η), W(u))·z zᵀ
```

Because `u` always lies strictly between `η` and the link evaluated at `y`, every step stays inside `u > 0` without overshooting the observation (even from zero coefficients if `refit_budget` skips the refit). `max_step` bounds `|u − η|`. Gamma solves `u` in closed form, and Tweedie converges in two or three scalar Newton iterations.

Evaluated against statsmodels' `GLM` across 16 adversarial streams of `3,000` rows (20 seeds each) after default refitting, the errors are small. On non-extreme adversarial streams (`η` near domain edge, rare categories near `0`, feature-sorted arrivals, heavy noise, misspecified means, zero weights), median errors sat at `0.03`–`0.21` standard errors. At 20 features and `10,000` rows, median error was `0.58` (worst `0.11`–`0.86` across the non-extreme cases). On extreme outlier streams (a target `1000×` its mean or initial target `1e6`), median errors were `0.8` to `1.6` standard errors (worst `6.2`, at most `16` null predictions after refit). Plain Fisher steps on those same streams drifted up to `58` standard errors with up to `933` null predictions.

**Target scaling under inverse and power links.** Because coefficients scale as `1/μ` (or `μ^(1 − p)`), dividing target units by 100 multiplies coefficients by 100, making the same `ridge` pull far harder toward zero. On the `3,000`-row benchmark (`ridge=1`), error versus unpenalized statsmodels `GLM` grew from `0.06` standard errors at `η ≈ 0.5` to `1.1` at `η ≈ 5` and `36` at `η ≈ 50`. Under `"log"`, rescaling target units merely shifts the intercept by its log. For `"inverse"` or `"power"` links, scale targets so `η` sits near `1`, or reduce `ridge`.

**Initial exact refit.** Before seeing `k` rows, underdetermined Fisher steps can diverge permanently—a Gamma row at very negative `η` steps by `y·e^|η|`, while an overestimated Poisson row starves curvature. `glm` therefore buffers each target's first learned rows, runs offline penalized IRLS to convergence, rebuilds `G`, and frees the buffer. By default (when `refit_rows` and `refit_span` are unset), buffer checks double from `max(16, 2 k)` rows up to `max_state_bytes` with no fixed feature-width cliff. The refit commits once `n_kish ≥ 16 edf` and `max_i h_i ≤ 1/16` (or ≥95% of rows satisfy `h_i ≤ 1/32` supplying half of `edf`), with every penalty pseudo-row ≤ `1/16` of its coefficient. Under log and logit links, each row's `η` must stay pinned within `0.25` so 16 all-zero counts never commit an unidentified rate. It commits early if decayed weight from the previous check drops to `7.5%` or at the byte cap, installing intermediate exact refits along the way. Groups reserve `max_state_bytes` against `refit_budget` (`1,280` concurrent refitting groups at defaults). Setting `refit_rows` fixes a row count (`0` disables refitting and activates `max_step = 1` instead). While the buffer fills, per-row `η` moves cap at `1` to keep early predictions safe. Using `max_step` bounds every step without a buffer, trading larger non-decaying bias for memory savings.

**Exact upward steps under the log link.** An upward Fisher step scales as `y μ^(1−p)` (variance power `p`) and can overshoot the row's optimum `ln y`. Without a refit or step cap, single extreme targets destabilized `19` of `100` Gamma streams (`300` rows) and `56` of `100` Tweedie streams (`p = 3`). Even after default refitting, a `1000×` spike destabilized `23` to `43` of `100`. Whenever the startup step cap is inactive, upward rows move `η` to the exact penalized-deviance root in `(η, ln y]` (still bounded by `max_step`), eliminating divergence across all tested seeds. For `p ≤ 2`, every upward row solves this scalar root so steps grow monotonically with `y` (guarding only past `ln y` made Poisson `y = 3.509` step `1.255` vs `0.945` for `3.516`). For `p > 2`, only rows whose Fisher step would pass `ln y` take the exact root, and downward rows always take standard Fisher steps. Each exact upward step takes four or five scalar Newton passes and serves as a safety net alongside refitting or `max_step`.

**Optional post-refit step cap (`max_step = 1`).** Once the refit commits, steps are uncapped by default so online learning tracks offline GLM closely. Under `"log"`, a Fisher step shifts `η` by leverage times `y/μ − 1`, so an extreme feature vector or rare count (`y = 1` at `μ = 0.05`) can push `η` past `1`. Across 20 calm `4,000`-row streams, `max_step = 1` left Poisson and Gamma predictions unchanged and tracked 20× mean shifts just as quickly. After a `1000×` outlier, it cut mean `log μ` error over the next `200` rows from `1.08` to `0.32` (Poisson) and `0.95` to `0.32` (Gamma). Against full-stream offline fits *including* the outlier, `max_step = 1` sat farther for Poisson (`24` vs `15` standard errors at `4,000` rows) and closer for Gamma (`0.86` vs `2.6`). Closest caps were `1`–`2` for Gamma and `2`–`4` for Poisson. Because capping alters the estimand, it stays opt-in.

**Spans and memory bounds.** `half_life`, `gap_cap`, and `refit_span` accept numeric clock units (rows without a clock) or calendar durations, while `refit_rows` counts positive-weight rows. `refit_span` buffers from a target's first learned row through the first row at least `refit_span` ahead on the exact clock (once at least one row per coefficient has arrived). On a unit clock, that covers `refit_span + 1` rows and matches `refit_rows = refit_span + 1` bit for bit. Both respect `max_state_bytes` (`256 KB` default, `64 MiB` max). Count buffers validate at spec construction, whereas clock-span buffers check arrival size dynamically, warning once per group at half capacity and failing with the group and byte count if exceeded.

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

### `holt` — Holt's linear trend

*API:* [`rheon.spec.holt`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt) — *Rust:* [`holt.rs`](../../crates/rheon-core/src/holt.rs) — *Outputs:* [fields](../OUTPUTS.md#holt)

Holt's linear trend and seasonal Holt-Winters smoothing, extrapolating each target's own level, slope, and optional seasonality.

Use `holt` as a feature-free baseline that feature-based regressions should beat. Run it beside a regression with `emit_sigma=True` to compare residual spread ([How wide is its error?](../DIAGNOSTICS.md#how-wide-is-its-error)), or compare both specs via [`seqtest`](regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) (`a` and `b`).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.holt), and output fields in [OUTPUTS.md](../OUTPUTS.md#holt). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), except `features`, which `holt` does not accept.

**Multi-horizon extrapolations (`forecast_spans`).** On plain level/trend fits, `forecast_spans` projects `forecast_<h>_<t> = l + b (s + Δ)` a clock span `Δ` ahead from pre-row state (`Δ = 0` equals `pred_<t>`). Its integral `forecast_sum_<h>_<t> = Δ (l + b (s + Δ/2))` accumulates that line over `[0, Δ]`. Each span is expressed in clock units (rows without a clock, or a duration like `"30d"`). `holt` does not emit horizon variances because analytical exponential-smoothing variance (`statsmodels`' `ETSModel`) assumes evenly spaced, equal-weight rows under fixed gains. Where those assumptions hold, analytical variance matches empirical error variance within `0.7%` at 1–10 steps across `195,000` simulated rows. Arbitrary clocks carry unknown future arrival counts, and `holt` keeps no noise variance state.

#### The update

Each observation updates level `l` and trend `b` using residual `e = y − pred` across elapsed clock `s` since the target's previous observation (accumulating steps capped at `gap_cap` or replaced by `session_gap`). Zero-weight rows and null targets leave `l` and `b` unchanged and carry their elapsed time forward into `s`. Let `W` and `V` be accumulated level and trend weights, and `S0`, `ā`, and `Q` be the weighted line-fit sums (weight, mean age, and age variance). Each row selects the larger of the textbook and line-fit gains:

```
λ_l = 0.5^(s/half_life)                        λ_b = 0.5^(s/trend_half_life)
pred = l + b·s                                 e = y − pred
textbook:  g_t = w/(λ_l·W + w)                 W' = λ_l·W + w
           h_t = w/(λ_b·V + w) · g/s           V' = λ_b·V + w     (s > 0)
line fit:  S0' = S0 + w     ā' = S0·(ā + s)/S0'     Q' = Q + S0·w·(ā + s)²/S0'
           g_f = w·(1/S0' + ā'²/Q')            h_f = w·ā'/Q'
l' = pred + g·e     g = g_f under half_life=inf, else max(g_f, g_t)
b' = b + h·e        h = h_f under trend_half_life=inf or at s = 0, else max(h_f, h_t)
```

With `trend=False`, the line fit is inactive: `g = g_t` at every half-life and `b = 0`. A target's first observation sets `l = y` and `b = 0` with no prediction. See *The textbook gains*, *The line fit*, and *Which gain a row takes* in the docstring's Notes.

#### Seasons, damping and the starts

Setting `seasonal="add"` or `"mul"` adds a cycle of `seasonal_periods` factors `S` spanning `period` clock units, and `damping_half_life` damps trend extrapolation. `start` selects initialization. `"warm"` uses the adaptive warm-start equations, and `"known"` starts from user-supplied initial states (supporting `forecast_spans` on non-seasonal, undamped fits). `"heuristic"` estimates initial states from the target's first rows (`10` rows, or `5` seasons) matching statsmodels' heuristic, then learns those rows while withholding them as `below_warm_rows` (or `below_min_weight` when `min_weight > 0`). Heuristic initialization aggregates rows in the same bucket by weighted mean. When a clock skips phases (such as Monday–Friday on a 7-day cycle), unvisited phases default to `0` (`"add"`) or `1` (`"mul"`). Any seasonal or damped fit requires `"known"` or `"heuristic"`. Under those modes, gains are fixed (`α = 1 − λ_l` at unit weight) and steps follow Holt-Winters with phase `p` and carried level `L`:

```
φ_s = φ·(1 − φ^s)/(1 − φ)  (s undamped)        φ = 0.5^(1/damping_half_life)
L = l + φ_s·b                                   pred = L + S[p]  or  L·S[p]
l' = α·y − α·S[p] + (1 − α)·L    (add)          l' = α·y/S[p] + (1 − α)·L    (mul)
b' = β·(l' − l)/s + (1 − β)·φ^s·b
S'[p] = γ·y − γ·L + (1 − γ)·S[p] (add)          S'[p] = γ·y/L + (1 − γ)·S[p] (mul)
```

Here `β = 1 − λ_b` and `γ = 1 − 0.5^(Δ/seasonal_half_life)`, where `Δ` is elapsed clock since phase `p` was last learned (one full period on evenly spaced rows). Weighted rows replace each gain `α` with `w·α/(λ + w·α)`. On unit-weighted row clocks, this recursion reproduces statsmodels' `ExponentialSmoothing` operation for operation, bit-identically on Linux x86-64.

Phase index `⌊m·(c − c₀)/P⌋ mod m` reads raw clock values `c` relative to first clock `c₀` (exact integer arithmetic on temporal/integer clocks, unaffected by `gap_cap` or `session_gap`). Null targets preserve phase position, and without a clock column, zero-weight rows do not advance phase. Under `"mul"`, any row whose target, new level, or new seasonal factor would be non-positive is predicted without learning and tagged `withheld_reason = "target_not_positive"`. Seasonal factors add `16` bytes per phase per target, and heuristic startup buckets reserve `36` bytes each, checked upfront against `max_state_bytes` (`256 KB` default).

#### Example

**Verify that a feature-based model beats the feature-free `holt` baseline.** Here a drifting trend rides under `2·x`. `ewridge` halves residual spread compared to `holt`, and `seqtest` confirms the improvement at the 5% level by row 15:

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
with_x predicts closer at the 5% level from row 15
```

Adding `x` cuts residual spread roughly in half (`1.14` vs `2.21`), and `seqtest` confirms the gain by row `15`.

#### See also

Related models and guides:

- [`seqtest`](regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting): sequential significance testing comparing a regression against `holt`.
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): feature-based regression to benchmark against `holt`.
- [How wide is its error?](../DIAGNOSTICS.md#how-wide-is-its-error): interpreting `sigma` across competing specs.
- [Choose Holt's smoothing](../how-to/choose-holts-smoothing.md): tuning level/trend half-lives and flat baselines.
- [Group on a column made in the query](../how-to/fit-one-model-per-group.md#group-on-a-column-made-in-the-query): fitting independent per-phase baselines by grouping.

#### Notes

**Line-fit gains prevent early-row anchoring.** Plain `1/n` gains pin the trend to row `1`, letting initial noise accumulate as `ln n`. Across 50 seeds (noise `0.5`), drift reached `11` on a flat `40,000`-row stream without decay and `6.3` over `10,000` rows at `half_life=10000`. Line-fit gains held worst-case error to `0.010` and `0.026`, matching exact weighted least squares.

**Reference parity.** With decay off, `holt` equals statsmodels' `WLS` on `(1, t)` to `1e-15` under any clock and weights. With finite half-lives, gains converge to statsmodels' fixed `Holt` gains within a few half-lives (from row `745` at half-lives `6` and `25`), matching statsmodels' `Holt` to `1e-12` from row `1,000` onward.

### `ar` — an autoregression on the target's own past

*API:* [`rheon.spec.ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar) — *Rust:* [`ar.rs`](../../crates/rheon-core/src/ar.rs) — *Outputs:* [fields](../OUTPUTS.md#ar)

Per-target autoregression (`AR(p)`) regressing each target on its own recent values and optional exogenous features via exponentially weighted least squares.

Use `ar` to predict a series one step ahead from its recent history without materializing lag columns in your query—the model maintains each target's lag buffer internally. With decay off, coefficients match statsmodels' `AutoReg` on identical rows. With finite `half_life`, coefficients adapt as dynamics drift. Every target runs an independent series with its own lag buffer and regression fit.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ar), and output fields in [OUTPUTS.md](../OUTPUTS.md#ar). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), with `features` optional.

#### The update

For lags `ℓ_1 < … < ℓ_q`, row `t` builds design vector `z_t = (y_{t−ℓ_1}, …, y_{t−ℓ_q}, x_t)` from the target's most recent learned values. Letting `W_y` be the target's learned weight and `S`, `r` its centered running means of `z zᵀ` and `z·y`:

```
pred_t = c + β·z_t                       from the fit before the row
W_y'   = λ·W_y + w                       a learned row of the target only
S'     = (λ·W_y·S + w·z zᵀ)/W_y'          r' = (λ·W_y·r + w·z·y)/W_y'
β      = (S + ridge·I)⁻¹ r                c = ȳ − β·z̄     after every learned row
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

- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares over custom cross-column lags built in a query.
- [`holt`](#holt--holts-linear-trend): exponential smoothing of level, trend, and seasonality without autoregressive lags.
- [`garch`](moments.md#garch--how-large-will-the-next-return-be): conditional variance dynamics rather than conditional mean.

#### Notes

**Reference parity.** With decay off, `ar` matches `AutoReg(y, lags, trend="c", exog=x).fit()` within `1e-9` relative error across `5,000` rows (tested for orders 2 to 5 and sparse lags `[1, 2, 12]`), handling null targets like `AutoReg(missing="drop")`. Under finite `half_life`, coefficients match statsmodels' `WLS` weighted by `w·0.5^(age/half_life)` within `1e-9`.

**Online order selection (`select`).** Ordering features before lags makes every smaller order a leading principal submatrix of the maximum-order Gram, so one Cholesky factor yields residuals for every tested order. AIC and BIC use Kish's effective count (exact row count without decay). With decay off, `select` matched `ar_select_order` on all twelve test series (true orders 1 to 4, AIC and BIC, with and without features). Under decay, it matched the minimum-criterion order from per-order `WLS` on all six test series.

### `isotonic` — a monotone function of one feature

*API:* [`rheon.spec.isotonic`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic) — *Rust:* [`isotonic.rs`](../../crates/rheon-core/src/isotonic.rs) — *Outputs:* [fields](../OUTPUTS.md#isotonic)

Online isotonic regression of each target on one feature, maintaining the best non-decreasing (or non-increasing under `increasing=False`) function over all prior rows.

Use `isotonic` for monotone calibration—mapping raw model outputs to probabilities or rankings to expected values—whenever direction is known without assuming a parametric curve. It matches scikit-learn's `IsotonicRegression` on identical rows and weights across full streams, row or clock windows, or exponential decay.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.isotonic), and output fields in [OUTPUTS.md](../OUTPUTS.md#isotonic). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), and `features` must contain exactly one column.

#### The update

For target `t` and prior learned rows `(x_i, y_i, w_i)` with decay weights `d_i` (`1` without decay):

```text
f_t  = argmin_f  sum_i w_i d_i (y_i - f(x_i))^2   subject to  f non-decreasing in x
f_t  <- min(max(f_t, y_min), y_max)
pred = f_t at the row's x, on the line between the two nearest x fitted
```

Tied feature values pool into one weighted mean first, and pool-adjacent-violators (PAV) merges neighboring monotone violations into weighted-mean blocks, backtracking whenever a merge violates preceding blocks to produce the unique least-squares optimum. Queries interpolate linearly between fitted knots like `numpy.interp`. Outside the observed feature range, predictions return null (`out_of_bounds="nan"`, default, tagged `not_identified`) or clamp to the nearest boundary (`"clip"`). A single distinct feature value predicts its constant mean everywhere.

**Local PAV repair avoids full refitting.** Because a block merge depends strictly on its constituent points, inserting a row leaves every untouched block valid. `isotonic` re-runs PAV only across the single block receiving the new row and merges outward with adjacent violating blocks (and performs the same local repair when a row exits a window). Runtime scales with touched block size rather than total distinct knots `m`. On a noisy trend (~`50` points per block at `m = 6,000`, arm64 macOS release, one target), local repair took `0.11 µs` (`100` knots), `0.45 µs` (`1,000`), and `2.2 µs` (`6,000`). Full refitting took `0.29`, `1.85`, and `10.9 µs`. Long flat regions form large blocks whose repair scales with that block's size, and inserting brand-new knots shifts higher knots.

Block values use compensated (Neumaier) sums recomputed from block points, breaking near-ties within a few ULPs via exact sums. Every merge therefore matches the exact offline PAV solution, reloaded states match live repaired fits bit for bit, and every knot value sits within rounding of the exact block mean.

**State bounds and rounding continuous inputs.** Each target stores either one weighted summary per distinct feature value (unbounded mode) or every active row sorted by feature and target (hard-window mode). Neither is fixed by spec settings, so memory checks `max_state_bytes` as rows arrive and stops on overflow naming the group. Because unrounded floating-point inputs generate unbounded distinct knots, round continuous inputs beforehand—for example, `pl.col("score").round(3)` caps `[0, 1]` to at most `1,001` knots and matches scikit-learn on the rounded column. Exponential decay alone never evicts old knots—only a hard window does.

**Clock-origin decay scaling.** Decay stores each row's weight as `w / decay(t_i - t_0)` relative to a moving clock origin `t_0` (rebased every `128` half-lives). Uniform rescaling leaves isotonic regression invariant, so existing weights need no per-row touch.

**Reference parity.** scikit-learn runs scipy's PAV (which re-multiplies block means by weights at each merge), so the two agree within a few ULPs wherever merges occur and bit for bit without merges. We checked `isotonic` against exact rational-arithmetic PAV across `46,540` predictions spanning twenty setups (ties, decay, row/clock windows, zero weights, clock gaps, binary targets). Both stay within `2.1e-15` on unit-scale targets, and `isotonic` matches or beats scikit-learn's mean error in every mode (`5.7e-17` vs `9.8e-17` on continuous unwindowed inputs). Decayed weights use one `exp2` call on elapsed clock, matching scikit-learn given the same weights.

### `krls` — online kernel regression

*API:* [`rheon.spec.krls`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls) — *Rust:* [`krls.rs`](../../crates/rheon-core/src/krls.rs) — *Outputs:* [fields](../OUTPUTS.md#krls)

Online kernel ridge regression (KRLS) fitting smooth nonlinear functions of multiple features in a reproducing kernel Hilbert space.

Use `krls` when targets depend smoothly and nonlinearly on feature combinations (curves, radial effects, or interactions) that linear regressions leave in residuals. Supported kernels are `"rbf"` (default, `exp(-gamma * ||x - y||²)`), `"laplacian"` (`exp(-gamma * ||x - y||_1)`), `"poly"` (`(gamma * x'y + coef0) ** degree`), and `"linear"` (`x'y`). All targets share one dictionary and kernel factor, so any row with a null target is predicted without learning. `ridge` acts on the sum scale, matching scikit-learn's `KernelRidge(alpha=ridge)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.krls), and output fields in [OUTPUTS.md](../OUTPUTS.md#krls). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes).

#### The update

`krls` supports two operating modes:

**ALD dictionary mode** (default without `window_rows` or `window_size`) keeps a dictionary `D = {d_1, ..., d_m}` of up to `max_atoms` rows (`100` default) and Cholesky factor `L_D L_Dᵀ = K_DD`. Each row `x` maps to whitened Nyström coordinates `z = L_D⁻¹ k(D, x)` with squared RKHS projection residual `δ = k(x, x) − ||z||²`. After prediction, if `m < max_atoms` and `δ > max(ald_threshold, 1e-12) · k(x, x)`, `x` joins `D` by extending `L_D` with `[zᵀ, √δ]` (no division by `δ`) and setting `ψ = [z; √δ]`. Otherwise `ψ = z`:

```text
pred = b + zᵀ θ                                     before the row is learned
S'   = λ S + w ψ ψᵀ        c' = λ c + w ψ yᵀ        (centered when fit_intercept)
(S' + ridge·I) θ' = c'     b' = ȳ' − θ'ᵀ ψ̄'
```

With decay off (`half_life=inf`, default), the Cholesky factor of `S + ridge·I` (and its centered form under `fit_intercept=True`) advances in `O(m²)` per row via orthogonal Givens rotations. With finite decay (`half_life` or `lam < 1`), `S` and `c` decay multiplicatively and refactor in `O(m³/3)`.

**Sliding-window mode** (`window_rows` or `window_size`, decay off) retains active positive-weight rows and maintains `L_W L_Wᵀ = K_WW + ridge · diag(1 / w)` in `O(W²)` per row. Evicting the oldest row applies a drift-free positive rank-1 Givens step, and appending extends `L_W` by one row. When `fit_intercept=True`, an unpenalized intercept is eliminated exactly via Schur complement on the ones vector (`b = (1ᵀ v_y) / (1ᵀ v_1)`, `α = v_y − v_1 bᵀ`). Under `window_size`, rows expire by clock age according to `closed` (`"right"` or `"both"`), and `predict` checks each query's clock against window expiration without mutating state.

**Conditioning safeguard.** Every solve checks that the diagonally scaled matrix `H` (window system, or `S + ridge·I` under decay) satisfies `3 m γ_{3m+1} ‖H⁻¹‖₁ < 1`. This matches `ewridge`'s digit-loss ceiling (`3.8e12` at `16` rows, `1.0e11` at `100`), withholding predictions as `ill_conditioned` past it. Dual weights `(y − fit)/ridge` cancel into rounding noise when kernel entries dwarf `ridge`. For example, a linear kernel on features near `1e10` with `ridge=1` drifted `1e4` standard deviations, where scikit-learn's least-squares fallback succeeds on some streams and misses by a standard deviation on numerically indistinguishable ones. Unscaled features under `"linear"` or `"poly"` kernels are the usual cause: standardize features, increase `ridge`, or use `rls` or `ewridge` for linear fits. Small `ridge` values on well-conditioned matrices pass freely. Most windows certify in `m` operations via `ridge`, while borderline cases estimate `‖H⁻¹‖₁` from the factor via Hager's method. In ALD mode, admission residuals must clear floating-point roundoff (unaffected at default `ald_threshold`).

**State footprint and throughput.** ALD stores `m(m + 1) + m·k + 2m·T` floats (plus `2m + 3T` with `fit_intercept=True`), and `window_rows` stores `W(W + 1)/2 + W·(k + 2T + 1) + 2T` floats. Both validate upfront against `max_state_bytes` (`256 KB` default, `64 MiB` ceiling). `window_size` adds `32` bytes per row for exact timestamps and checks the cap on arrival, warning once past half capacity and refusing chunks before exceeding it. Measured on an Apple M4 Pro (arm64 release build, one target, load average `6`–`7`, 2026-11-27):

| mode | settings | µs a row | state |
|---|---|---:|---:|
| ALD, no decay | `k=5`, `max_atoms=50` | 2.12 | 24.3 KB |
| ALD, no decay | `k=5`, `max_atoms=100` | 6.67 | 86.8 KB |
| ALD, no decay | `k=20`, `max_atoms=100` | 6.91 | 98.5 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=50` | 12.0 | 24.3 KB |
| ALD, decayed (`λ=0.99`) | `k=5`, `max_atoms=100` | 83.3 | 86.8 KB |
| `window_rows=50` | `k=5` | 3.94 | 13.9 KB |
| `window_rows=100` | `k=5` | 12.6 | 46.6 KB |

**Reference parity.** Across a 50-seed grid spanning all four kernels, varying weights, and both intercept settings, uncapped ALD matches `KernelRidge(alpha=ridge)` to `1.3e-15` and decayed ALD matches arrival-whitened `Ridge` to `8.7e-16`. Well-conditioned sliding windows match `KernelRidge` to `6.4e-16` (`fit_intercept=False`) and Nyström + `Ridge` to `2.3e-14` (`fit_intercept=True`). Capped ALD (`max_atoms=50`) stays within `1.7%` of offline `KernelRidge` held-out MSE at worst.

### `vector_ar` — a vector autoregression with Granger tests

*API:* [`rheon.spec.vector_ar`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar) — *Rust:* [`vector_ar.rs`](../../crates/rheon-core/src/vector_ar.rs) — *Outputs:* [fields](../OUTPUTS.md#vector_ar)

Joint vector autoregression (`VAR(p)`) regressing multiple targets on all targets' recent lags and optional exogenous features, with per-row Granger causality tests.

Use `vector_ar` when past values of one series help predict another, or to test Granger causality online. Every row emits the declared causality test statistics and p-values, while [`ModelBank.vector_ar`](https://rheon-dev.github.io/rheon/rheon.html#rheon.polars.ModelBank.vector_ar) exposes impulse responses (with standard errors), variance decompositions (`fevd`), characteristic roots, long-run means, and order-selection criteria. With decay off, coefficients, standard errors, and tests match statsmodels' `VAR(y, exog).fit(p)`.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.vector_ar), and output fields in [OUTPUTS.md](../OUTPUTS.md#vector_ar). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes), with `features` optional.

#### The update

Row `t` forms design vector `z_t = (x_t, y_{t−1}, …, y_{t−p})` of length `d = e + kp` (`e` features, `k` targets) using the targets' most recent learned values. Because every target equation shares the same inputs, least squares solves all equations from shared centered means `S_zz`, `S_zy`, and `S_yy` (of `z zᵀ`, `z yᵀ`, and `y yᵀ`):

```
pred_t = c + Bᵀ z_t                       from the fit before the row
W_y'   = λ·W_y + w                        a learned row only
M'     = (λ·W_y·M + w·v vᵀ)/W_y'           v = (z_t, y_t), M holding the three
B      = (S_zz + ridge·I)⁻¹ S_zy           c = ȳ − Bᵀ z̄     at each solve
SSE    = S_yy − S_zyᵀ B                    the residual co-moments
```

A row counts as learned only when `w > 0` and every target is non-null, entering the lag buffer and advancing `M` once `p` prior learned rows exist. Zero-weight rows and rows with any null target skip lag steps (though rows with null targets still emit predictions for all targets). Lags count learned rows rather than clock units, and session changes or gaps beyond `gap_cap` empty the lag buffer while keeping fitted sums. Predictions begin once `S_zz + ridge·I` is positive definite with every Cholesky pivot above `1e-10` of its diagonal (otherwise withheld as `not_identified`). Solves follow `ewridge`'s schedule, reusing one Cholesky factor `S_zz = L Lᵀ` for coefficients, standard errors, and causality tests. With Kish count `n = W_y² / Σw²`, `df = n − (d+1)`, and `Σ_u = SSE·n/df`, testing lag columns `R` of series `J` in equations `E` computes the Wald statistic without a restricted fit:

```
λ = df · tr(SSE_E⁻¹ βᵀ G⁻¹ β)              G = (S_zz⁻¹)_RR,  β = B[R, E]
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
- [`ewridge`](#ewridge--exponentially-weighted-ridge-regression): least squares on custom lag columns built in a query.

#### Notes

**Choosing between `ar` and `vector_ar`.** Use `ar` when targets evolve independently, go null on different rows (each target keeps its own lag buffer), or number in the dozens: per-row work is `k (p + e)²`. Use `vector_ar` for cross-series lead-lag effects, Granger tests, impulse responses, or variance decompositions when targets arrive together. Its per-row work is `(kp + e + k)²` on shared running means, and any missing target skips learning. With one target and no features, both produce identical fits to rounding.

**Reference parity.** With decay off, `vector_ar` matches statsmodels' `VAR(y, exog).fit(p).params` within `1e-12`, standard errors (`bse`) within `1e-11`, and `select_order` criteria within `1e-13`. Both `test_causality` and `grangercausalitytests` match within `1e-11` (p-values `1e-10`), and impulse responses, their standard errors, and `fevd` match within `1e-10`. Under finite `half_life`, coefficients match per-equation statsmodels `WLS` weighted by `w·0.5^(age/half_life)` within `1e-11`.

**Test calibration under decay.** Covariance uses Kish's effective count in `(S_zz⁻¹/n) ⊗ Σ_u` (matching statsmodels without decay). Across `1,000` independent 2-series `VAR(1)` null streams (`2,000` rows), the 5% F test rejected `4.4%` at `λ = 0.99` (~`199` effective rows) and `3.6%` at `λ = 0.95` (~`39`). The test holds its nominal size once memory covers a few hundred rows, and stays slightly conservative below that.

**Fixed state bounds.** State holds lag buffers (`8kp` bytes), running means across `d + k + 1` dimensions, and the latest solve, validated upfront against `max_state_bytes`. The default `256 KB` fits up to `41` lags of `2` targets, `15` of `5`, or `7` of `10`.

### `hoeffding_tree_regressor` — incremental regression tree

*API:* [`rheon.spec.hoeffding_tree_regressor`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor) — *Rust:* [`hoeffding_tree_regressor.rs`](../../crates/rheon-core/src/hoeffding_tree_regressor.rs) — *Outputs:* [fields](../OUTPUTS.md#hoeffding_tree_regressor)

Incremental FIMT regression tree with mean leaves—one independent tree per target—growing splits via bounded quantization observers inside a fixed per-group byte cap.

Use `hoeffding_tree_regressor` when targets depend nonlinearly on features or feature interactions missed by linear fits. Each tree routes rows through axis-aligned splits and predicts the weighted target mean of the reached leaf. Prefer [`ewridge`](#ewridge--exponentially-weighted-ridge-regression) for linear relationships and [`isotonic`](#isotonic--a-monotone-function-of-one-feature) for monotone curves in one feature.

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hoeffding_tree_regressor), and output fields in [OUTPUTS.md](../OUTPUTS.md#hoeffding_tree_regressor). It refuses exponential decay (`half_life`, `lam`, `min_settled_frac`) and hard windows, treating row weights as frequency weights.

#### The update

Each target maintains its own tree. On arrival, each tree routes the row from the root (`x[f] <= threshold` goes left) to a leaf and emits that leaf's pre-row weighted target mean. When `w > 0` and the target is non-null, the leaf updates target statistics `(W, mean, S)` (sample variance `S / (W - 1)`). If active, the leaf updates one bounded quantization observer per feature: bucket index `floor(x / radius)`, up to `max_slots` buckets per feature, folding overflow buckets into the nearest existing bucket. Every `grace_period` of learned weight at a leaf, each observer tests midpoints between adjacent sorted buckets by variance reduction over `{slots <= i - 1} | {slots >= i}`:

```text
VR   = var(S_obs) - (W_l / W_obs) var(S_l) - (W_r / W_obs) var(S_r)
       (0 when W_l < min_child_weight or W_r < min_child_weight)
eps  = sqrt(ln(1 / delta) / (2 W))
split when  VR(best) > 0  and  (VR(second) / VR(best) < 1 - eps  or  eps < tau)
```

Under the default `merit_preprune = True`, proposed splits must clear a Bonferroni-adjusted two-sample `t` test at level `delta` across evaluated cuts so pure noise never triggers splits. Setting `merit_preprune = False` reproduces classic FIMT-DD (Ikonomovska, Gama, and Dzeroski 2011) and river, where the tie-break `eps < tau` eventually splits pure noise. Because any greedy one-step test examines single-feature cuts, pure parity interactions like `y = sign(x0) sign(x1)` look identical to noise at the root and will not split under `merit_preprune = True`. Set `merit_preprune = False` if the root must force an initial tie-break split so children can uncover the interaction. All transcendentals run through pure-Rust `libm` so splits and saved states match across platforms.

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
tree  tail MAE: 0.269
ridge tail MAE: 1.059
```

#### Notes

**Per-group memory cap and dynamic leaf deactivation.** `max_state_bytes` defaults to `256 KB` (up to `64 MiB`), divided equally across targets. Each active leaf's observers occupy `features × (2 + 40 × max_slots)` bytes. If a target's share fits fewer than four active leaves, spec construction emits a `ReadinessWarning` suggesting a smaller `max_slots`. Trees never refuse chunks at the cap: splitting pauses once tree structure alone would exceed the budget. After every split—and every `ceil(grace_period) * max(1, active_leaves)` learned rows while capped—leaves are ranked by squared target deviation `S` so only top-ranked leaves keep observers within remaining bytes. Deactivated leaves continue stepping their target means and reactivate with empty observers if their `S` rises back into range.

### `sarima` — seasonal ARIMA, estimated online

*API:* [`rheon.spec.sarima`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima) — *Rust:* [`sarima.rs`](../../crates/rheon-core/src/sarima.rs) — *Outputs:* [fields](../OUTPUTS.md#sarima)

Online seasonal ARIMA with optional exogenous features (`SARIMAX(order, seasonal_order, trend="n")`), estimating parameters directly on the stream.

Use `sarima` to predict a series one step ahead when moving-average terms or seasonal differencing are essential—such as hourly load with a daily cycle or weekly counts. The model performs exact differencing and maintains its own lag buffers. All learned rows receive equal weight (exponential decay is not supported).

Keyword arguments, defaults, and refusals live in its [docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.sarima), and output fields in [OUTPUTS.md](../OUTPUTS.md#sarima). Shared spec settings live in [What every spec takes](../MODELS.md#what-every-spec-takes). `features` is optional, and `half_life` and `lam` are refused.

#### The update

Let `B` be the backshift operator, `w_t = (1 − B)^d (1 − B^s)^D y_t` the differenced target, and `xw` the differenced features in `φ(B) Φ(B^s) (w_t − xw_tᵀβ) = θ(B) Θ(B^s) e_t`. Each target buffers incoming rows until Kish's count `(Σw)²/Σw²` exceeds the parameter count plus `d + sD`, then maximizes concentrated conditional log-likelihood in `SARIMAX`'s unconstrained parameterization `x`. An initial fit is accepted only when it converges strictly inside stationarity and invertibility bounds and every standard error stays at or below `max_se` (`0.1`). That bound checks raw standard errors for ARMA parameters, standardized standard errors (multiplied by feature spread over innovation spread) for feature slopes, and relative standard errors for `σ²`. The feature check catches collinear inputs that leave ARMA polynomials identified while leaving individual slopes indeterminate. With two features correlated `0.99995`, polynomial standard error hit `0.044` while standardized feature standard error stayed at `3.7` (still `2.1` at `1,233` rows), whereas a `0.5`-correlated pair passed at `366` rows. Rejected initial fits keep buffering and retry whenever Kish's count grows by 50%. Once accepted, each learned row of weight `w` steps via recursive prediction error (`ψ = −∂e/∂x`):

```
pred_t = xw_tᵀβ − Σ A_i z_{t−i} + Σ C_j e_{t−j}      z = w − xwᵀβ
V'     = V + w,   a = w/V'
R'     = R + a (ψψᵀ − R)
x'     = x + a R'⁻¹ ψ e_t
σ²'    = σ² + a (e_t² − σ²)
```

Here `A` and `C` hold the non-leading coefficients of `φ(B)Φ(B^s)` and `θ(B)Θ(B^s)`, and `pred` inverts differencing back to the original level. Zero-weight rows and null targets preserve seasonal lag alignment without changing parameters and predict through cleanly. Before startup acceptance, rows emit `withheld_reason = "below_warm_rows"` while buffering or `"not_identified"` while trial fits remain above `max_se`.

#### Notes

**Reference parity.** Across fifty `3,000`-row seeds of `(1,0,0)(0,0,1,4)`, `(1,0,1)`, and `(0,1,1)`, startup opened between `162` and `366` rows. Final online parameters landed within `0.0071` of statsmodels' `SARIMAX.fit` on every ARMA term and `0.0042` relative on `σ²` (`≤ 0.35` standard errors).

**State footprint.** After startup, each target uses `9 (n + 2 + n² + L (6 + 2k))` bytes, with `n = k + p + q + P + Q` and `L = max(p + sP, q + sQ, 1)`. That comes to `1,548` bytes for `(1,1,1)(1,1,1,24)` and `9,324` bytes at `s = 168`. During startup buffering, each buffered row takes `9 (2 + k)` bytes under `max_state_bytes`.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Moments and correlation](moments.md) — running covariances, volatility, distributions, quantiles, and dependence.
- [Clustering and classification](clustering.md) — online clusters and supervised Gaussian or tree classifiers.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov regimes, sequential tests, and Hawkes processes.
- [Bandits and anomaly detection](bandits-anomalies.md) — contextual bandits and streaming anomaly detectors.
