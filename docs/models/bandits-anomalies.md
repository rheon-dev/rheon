<!-- kind: reference -->
# Bandits and anomaly detection

Three models recommend contextual actions or score how anomalous each incoming row looks relative to recent history. Randomized policies and tree ensembles draw from a counter-based Philox4x64-10 PRNG keyed by `(seed, group)`, guaranteeing identical draws across chunk boundaries, save and resume, and operating systems. Shared notation, stream parameters, warm-up gates, and memory caps live in [Models](../MODELS.md).

| model | learns by | state / per-row cost | decay (`half_life`) | hard window (`window_size`) | start here when |
|---|---|---|---|---|---|
| [`bandit`](#bandit--linear-contextual-bandits) | solve | $`O(K d^2)`$ per arm, $`O(d^2)`$–$`O(d^3)`$ | decays arm data (prior stays fixed) | refused | contextual action selection (LinUCB, LinTS, epsilon-greedy) |
| [`half_space_trees`](#half_space_trees--streaming-half-space-trees-anomaly-detection) | accumulate | $O(T \cdot 2^h)$ mass arrays, $O(T h)$ | refused (tumbling `window_rows` or `window_size`) | tumbling `window_rows` or `window_size` only | multimodal anomaly scoring with learned or explicit bounds and arbitrary weights |
| [`random_cut_forest`](#random_cut_forest--robust-random-cut-forest-anomaly-detection) | step | $O(T \cdot N d)$ FIFO trees, $O(T \log N)$ | refused (FIFO `tree_size` ring) | FIFO `tree_size` only | unbounded multimodal or shingled sequence anomalies (`0`/`1` weights) |

Tree anomaly detectors catch anomalies that elliptical Mahalanobis distances miss, such as points inside a concentric ring:

![Ring stream anomaly detection comparing ew_cov Mahalanobis distance with random_cut_forest](../assets/ring-anomalies.svg)

### `bandit` — linear contextual bandits

*API:* [`rheon.spec.bandit`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.bandit) — *Rust:* [`bandit.rs`](../../crates/rheon-core/src/bandit.rs) — *Outputs:* [fields](../OUTPUTS.md#bandit)

Disjoint linear contextual bandit over a logged `(arm, reward)` stream supporting LinUCB (`policy="linucb"`), linear Thompson sampling (`policy="lints"`), and linear epsilon-greedy (`policy="epsilon_greedy"`). Every row is predicted strictly before learning its logged `(arm, reward)`. Rows with null `arm`, null `reward`, or weight `0` still emit recommendations without modifying any arm's fit.

| property | specification |
|---|---|
| **Use when** | You select discrete actions from context features on logged `(arm, reward)` streams via LinUCB, linear Thompson sampling, or epsilon-greedy. |
| **Inputs & outputs** | `features`, `arm`, `reward`, `arms` → `arm`, `score`, `score_<arm>`, optional `p_arm` (`epsilon_greedy`), `coef`. |
| **Cost & state** | $O(d^2)$ per row without decay or $O(d^3)$ per decayed arm refactor; $O(K d^2)$ state validated upfront against `max_state_bytes`. |
| **Decay & window** | `half_life` decays each arm's data and the pooled context, reward, and noise moments while keeping the standardized `ridge * I` prior undecayed; refuses `window_size`. |
| **Warm-up & gates** | Default `min_weight=0` (checked on observed-reward weight); null `arm`/`reward` or weight `0` still recommends without learning; before `sigma_hat` is identified, exploratory policies pull arms in turn. |

#### Update rule

The model tracks pooled exponentially decayed context moments `(m, v)` (or raw second moments `raw` when `fit_intercept=False`), pooled running mean reward `m_r` (`0` when `fit_intercept=False`), and each arm's decayed reward sum of squares `S_yy,a`, each read strictly before predicting the incoming row. Active feature coordinates are those with positive spread (`v_j > 0`, or `raw_j > 0` without an intercept). Constant features take no prior and carry slope `0` until they vary.

In standardized coordinates `u = [1, (x_j - m_j) / √v_j]` over active features (or `[x_j / √raw_j]` without an intercept), each arm `a` uses an undecayed prior of `ridge` pseudo-rows (`ridge · I` here, or $`A_0 = \text{ridge} \cdot \begin{bmatrix} 1 & m^\top \\ m & m m^\top + \mathop{\mathrm{diag}}\nolimits(v) \end{bmatrix}`$ in raw coordinates). That prior adds to the arm's decayed data `(D_a, d_a)` centered on `m_r`:

```math
\begin{aligned}
A_a &= \text{ridge} \cdot I + D_a, & \theta_a &= A_a^{-1} d_a \\
\text{RSS}_a &= \max\!\left(0,\; S_{yy,a} - d_a^\top A_a^{-1} d_a - \text{ridge}\,\lVert\theta_a\rVert^2\right), &
\text{df}_a &= \dim(u) - \text{ridge}\mathop{\mathrm{tr}}\nolimits(A_a^{-1}) \\
\hat{\sigma} &= \sqrt{\frac{\sum_a \text{RSS}_a}{W - \sum_a \text{df}_a}}, &
\text{width}_a &= \hat{\sigma} \sqrt{u^\top A_a^{-1} u} \le \hat{\sigma} \frac{\lVert u \rVert}{\sqrt{\text{ridge}}} \\
\text{LinUCB:} \quad \text{score}_a &= m_r + u^\top \theta_a + \alpha \cdot \text{width}_a \\
\text{LinTS:} \quad \text{score}_a &= m_r + u^\top \tilde{\theta}_a, & \tilde{\theta}_a &\sim \mathcal{N}\!\left(\theta_a,\; (\alpha \hat{\sigma})^2 A_a^{-1}\right) \\
\text{epsilon\_greedy:} \quad \text{score}_a &= m_r + u^\top \theta_a
\end{aligned}
```

Here `alpha` is measured in units of posterior standard deviations. For `"linucb"`, the default `alpha="auto"` sets $`\alpha = t_{\nu}\!\bigl(1 - (1 - \texttt{confidence}) / (2K)\bigr)`$ — the simultaneous two-sided Student-$`t`$ upper quantile across $`K`$ arms at `confidence` (default `0.95`) with $`\nu = \max(1, W - \sum_a \text{df}_a)`$. For `"lints"`, `alpha` defaults to `1.0` for exact posterior sampling.

Each row decays arm data over the incoming step before reading so clock gaps widen exploration before choosing an arm. On a positive-weight row with logged `(arm, reward) = (a*, r)`:

```math
\begin{aligned}
D_{a^*} &\leftarrow \lambda D_{a^*} + w\, u u^\top, &
d_{a^*} &\leftarrow \lambda d_{a^*} + w (r - m_r) u, &
\text{weight\_sum} &\leftarrow \lambda \cdot \text{weight\_sum} + w
\end{aligned}
```

Pooled context moments `(m, v)`, reward mean `m_r`, and per-arm centered reward sums of squares `S_yy,a` update at the same decay `λ`, and each arm stores arm-centered moments to avoid cancellation under large feature or reward shifts. Because `sigma_hat` reads each arm's ridge residual sum of squares directly, adding any constant to every reward or scaling a common context feature leaves `sigma_hat` and every arm pull unaffected.

#### Notes

**Scale and shift equivariance.** The prior is `ridge · I` in pooled standardized coordinates, the intercept prior is centered on `m_r`, and exploration widths multiply by `sigma_hat`. Arm recommendations are therefore invariant to rescaling rewards by any positive constant, shifting rewards by any constant (when `fit_intercept=True`), and rescaling or shifting any feature independently. A row before any reward is learned differs: every arm scores `0` there whatever the rewards' level. Before `sigma_hat` is positive (or while no feature has spread under `fit_intercept=False`), exploratory policies (`"linucb"` with `alpha > 0`, `"lints"`) pull arms in turn (least decayed learned weight first).

**Discounted covariance and prior reversion.** Under finite `half_life`, `bandit` keeps $\hat{\sigma}^2 A_a^{-1}$ — the posterior covariance of the discounted linear model — rather than the heteroskedastic sandwich $A_a^{-1} B_a A_a^{-1}$. Russac, Vernade, and Cappé (2019)'s D-LinUCB bound pairs that sandwich with an explicit non-stationarity drift term. Keeping the discount-model standard deviation $\hat{\sigma}\sqrt{u^\top A_a^{-1} u}$ lets an unlogged arm's width grow smoothly back toward $\hat{\sigma}\lVert u \rVert / \sqrt{\text{ridge}}$ while its posterior mean reverts to an average arm (`m_r` with an intercept, `0` without), sending the policy back to abandoned arms instead of locking them out. Decaying the ridge prior alongside data would instead double unlogged arm widths every two half-lives until overflow. Widths exceeding $\lVert u \rVert / \sqrt{\text{ridge}}$ from near-singular rounding clamp to that bound.

**Row weights.** Each row's weight is read over the decayed mean weight of the rows that taught any arm, $\bar w = \sum \lambda^{\text{age}} w / \sum \lambda^{\text{age}}$, in `D_a`, `d_a`, `S_yy,a`, and `W`. The decayed weight `W` then counts rows, as `ridge` and `df_a` do, so multiplying every weight by one constant changes no score, no exploration width, and no recommended arm. The mean is pooled over the arms because they share one noise scale: a row of twice the weight tells its arm twice as much, whichever arm it is. $\bar w$ is exactly `1` while every weight is `0` or `1`.

**Random draw indexing.** `"lints"` and `"epsilon_greedy"` index Philox draws by prior positive-weight learned rows plus preceding unlearned positive-weight evaluation rows (in `predict` or under `embargo`). That guarantees fresh draws per decision and exact `p_arm`, while zero-weight rows share the next row's draw and leave pooled moments and `sigma_hat` unchanged.

**Weights and warm-up.** `weight_sum` tracks decayed weight across all positive-weight rows, whereas `min_weight` checks only decayed weight from rows with observed rewards that actually stepped an arm.

**Cross-platform determinism.** With no decay, IEEE arithmetic, `sqrt`, and portable `libm` special functions (for `alpha="auto"`) produce outputs that match to the bit on every platform. Under decay, platform `λ` math keeps results matching within platform rounding.

**Outputs.** Emits `arm` (`Enum` of `arms`), `score`, per-arm `score_<arm>` in `arms` order, `p_arm` (only for `policy="epsilon_greedy"`), `weight_sum`, `settled_frac`, and `withheld_reason`. Each row also includes flattened per-arm `coef` in raw feature coordinates (`[intercept] + features`, indexed by `(arm, term)` in `rp.spec.coef_index`), with slope `0` for any feature without observed spread yet.

**State budget.** `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`) is checked upfront against per-group state, storing each arm's arm-centered moments, reward sum of squares, and decay, pooled context and reward moments, and each arm's cached Cholesky factor.

### `half_space_trees` — streaming Half-Space Trees anomaly detection

*API:* [`rheon.spec.half_space_trees`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.half_space_trees) — *Rust:* [`hst.rs`](../../crates/rheon-core/src/hst.rs) — *Outputs:* [fields](../OUTPUTS.md#half_space_trees)

Unsupervised streaming Half-Space Trees anomaly detector (Tan, Ting, and Liu 2011) over numeric features. An ensemble of `n_trees` full binary trees of depth `height` is drawn once from Philox over feature `limits`. By default (`limits=None` or `limits="learned"`), each omitted feature's bounds are learned from the withheld first tumbling window. Passing explicit `limits` freezes those bounds upfront and preserves `river.anomaly.HalfSpaceTrees` parity to the bit.

| property | specification |
|---|---|
| **Use when** | Normal rows form multimodal or non-convex shapes and you need weight-scale-invariant `[0, 1]` anomaly scores; use [`random_cut_forest`](#random_cut_forest--robust-random-cut-forest-anomaly-detection) when feature ranges drift continuously after the first window or when shingled sequences matter. |
| **Inputs & outputs** | `features` (no `targets`), optional `limits` (learned from the first window when omitted) → `score` in `[0, 1]` (values near 1 are sparse anomalies). |
| **Cost & state** | $O(T h)$ descent per row; compact $O(T \cdot 2^h)$ mass arrays (`81,785` bytes at default `10` trees, height `8`) plus $2k$ learned-limit floats within `max_state_bytes`. |
| **Decay & window** | Refuses `half_life` and `lam`; forgets via tumbling mass-profile swaps every `window_rows` learned rows, or every `window_size` of the clock. |
| **Warm-up & gates** | Default `min_weight=0`; first tumbling window (`window_rows` learned rows, or `window_size` of the clock) withholds `below_warm_rows`. `weight_sum` and `min_weight` read the weight of the reference window the row is scored against, so a clock window that held few rows withholds the rows scored against it. |

#### Update rule

Each node tracks reference-window mass `r` and latest-window mass `l`. On row `x`, each tree `t` starts at the root (`d = 0`) and sums `r_{t,d}(x) · 2^d` over every visited node along `x`'s path. Traversal stops after visiting the first node with `r_{t,d}(x) < 0.1 · r_root` or at depth `height` (stopping depth `d_t(x)`):

```math
S_t(x) = \sum_{d=0}^{d_t(x)} r_{t,d}(x) \cdot 2^{d}, \qquad
\text{score}(x) = 1 - \frac{\sum_{t=1}^{n_{\text{trees}}} S_t(x)}{n_{\text{trees}} \cdot r_{\text{root}} \cdot (2^{\text{height}+1} - 1)}
```

Positive-weight rows add `w` to `l` along every root-to-leaf path. Every `window_rows` positive-weight rows, the latest mass profile replaces the reference profile (`r ← l`, `l ← 0`).

**Learned `limits`.** When `limits` is `None`, `"learned"`, or omits a feature (or sets `{"col": "learned"}`), that feature's bounds are learned from the weighted 5th and 95th quantiles $(q_{05}, q_{95})$ of the positive-weight rows in the withheld first window. The box centers at $(q_{05} + q_{95}) / 2$ with half-width $1.7 \cdot (q_{95} - q_{05})$, falling back to the observed span or a symmetric box when $q_{95} = q_{05}$. Using quantiles rather than raw extrema keeps early outliers from flattening the workspace while still placing a clean bulk in the middle half of the box. When the first window closes, trees build on `[0, 1]^k`, map linearly onto each feature's resolved bounds for per-feature shift and positive-scale equivariance, and replay the first-window buffer into `r` before freeing it. Scores emit from the second window onward.

**Explicit `limits` and overflow warning.** Passing explicit `limits` builds the trees immediately on the configured boxes with no first-window row buffer and matches `river.anomaly.HalfSpaceTrees` to the bit on shared draws. If more than `10%` of an explicit feature's first-window weight falls outside its configured bounds, a one-time `ReadinessWarning` names the out-of-range share so mis-specified limits do not silently invert scores.

**Swapping on the clock.** `window_size` replaces the row count with a span of the clock, a number of its units, or a duration such as `"1h"` on a temporal clock. The first window starts at the first learned row's stamp. A row stamped at least `window_size` past that start finds the window closed, and a row exactly one window on has left it. The swap happens before the row is predicted, so the row reads against the profile it swaps in, and its stamp starts the next window. A gap of several windows triggers one swap, leaving the last window that held rows as the reference profile. A zero-weight row counts in no clock, reads against the profile its stamp finds, and starts or closes no window. With no clock column each row is one unit, so `window_size = n` swaps on the same rows as `window_rows = n`. State adds one stamp for the window's start regardless of how many rows a window holds.

#### Notes

**First tumbling window.** Until the first window (`window_rows` learned rows, or `window_size` of the clock) finishes, no reference mass profile exists and scores emit null with `withheld_reason = "below_warm_rows"`.

**Weight-scale invariance and River parity.** Because both the threshold `0.1 · r_root` and denominator `n_trees · r_root · (2^{height+1} - 1)` scale with `r_root`, uniform weight scaling leaves `score` invariant. With explicit `limits` and unit weights, scores match River's `HalfSpaceTrees` to the bit on identical trees.

**Compact saved state and checked caps.** Split features and thresholds reconstruct deterministically from `(seed, group, spec name, limits)` on restore. Saved state stores only mass arrays `l`/`r`, counters, and `2k` learned-limit floats when limits are learned, plus a temporary first-window row buffer freed once the first window closes. State sizing uses overflow-safe checked arithmetic and fallible allocation validated upfront against `max_state_bytes` (`256 KiB` default, at most `max_total_bytes`), cleanly refusing oversized forests before allocating. The default `10`-tree, height-`8` forest takes `81,785` bytes with explicit limits, while taller forests need a larger cap.

#### See also

Related guides and anomaly detectors:

- [Detect streaming anomalies](../how-to/detect-streaming-anomalies.md): compare `half_space_trees` and `random_cut_forest` on multi-modal streams, tune `limits` and `window_rows`, and inspect withholding behavior.
- [`random_cut_forest`](#random_cut_forest--robust-random-cut-forest-anomaly-detection): unbounded streaming tree ensemble with optional sequence shingling.
- [Flag joint outliers](../how-to/flag-joint-outliers.md): parametric Mahalanobis distance with [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments) for unimodal streams.

### `random_cut_forest` — Robust Random Cut Forest anomaly detection

*API:* [`rheon.spec.random_cut_forest`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.random_cut_forest) — *Rust:* [`rcf.rs`](../../crates/rheon-core/src/rcf.rs) — *Outputs:* [fields](../OUTPUTS.md#random_cut_forest)

Unsupervised streaming Robust Random Cut Forest anomaly detector (Guha et al. 2016) with optional shingling (`shingle_size >= 1`). Unlike Half-Space Trees, it needs no prior feature bounds: each tree keeps a FIFO ring of up to `tree_size` points partitioned by bounding-box-proportional random cuts.

| property | specification |
|---|---|
| **Use when** | Normal data is multimodal or unbounded without known `limits`, or anomalies span multi-row sequences (`shingle_size > 1`); use [`half_space_trees`](#half_space_trees--streaming-half-space-trees-anomaly-detection) when continuous row weights are needed. |
| **Inputs & outputs** | `features` (no `targets`) → `score` (mean CoDisp in `[0, tree_size]`, larger values are stronger anomalies). |
| **Cost & state** | $O(T \log N)$ tree insert/evict per row; $O(T N d)$ FIFO cut trees within `max_state_bytes`. |
| **Decay & window** | Refuses `half_life`, `lam`, and `window_size`; forgets via per-tree FIFO eviction past `tree_size` (`0`/`1` weights only). |
| **Warm-up & gates** | Default `min_weight=0`; withholds `below_warm_rows` until `shingle_size` consecutive rows fill the shingle buffer. |

#### Update rule

Every internal node enforces strict cut separation (`left <= cut < right`). Before mutating the forest, each query `x` computes the collusive displacement (CoDisp) that inserting `x` would induce:

```math
\begin{aligned}
\mathop{\mathrm{CoDisp}}\nolimits_t(x) &= \max_{u \text{ on path from } x \text{ to root}} \frac{\mathop{\mathrm{mass}}\nolimits(\mathop{\mathrm{sibling}}\nolimits(u))}{\mathop{\mathrm{mass}}\nolimits(u)} \\
\text{score}(x) &= \frac{1}{n_{\text{trees}}} \sum_t \mathop{\mathrm{CoDisp}}\nolimits_t(x)
\end{aligned}
```

On rows of weight `1`, each tree then inserts `x` via counter-based Philox cuts and evicts its oldest point once size exceeds `tree_size`.

#### Notes

**Evict after evaluating and 0/1 weights.** Evaluating CoDisp prior to eviction guarantees `ModelBank.predict` matches the next `fit_predict` row to the bit and zero-weight rows leave forest state unchanged to the bit. Because trees count discrete points rather than continuous weights, usable row weights must be `0` or `1`, and any other weight is refused naming the row.

**Shingling and memory cap.** Setting `shingle_size > 1` concatenates the last `shingle_size` consecutive rows into a `(k · shingle_size)`-dimensional vector. Session boundaries and gaps past `gap_cap` clear the shingle buffer and withhold scores with `withheld_reason = "below_warm_rows"` until `shingle_size` consecutive rows accumulate. `max_state_bytes` defaults to the larger of `256 KiB` and the default forest footprint at the spec's width (at most `max_total_bytes`), so the default forest always builds.

#### See also

Related guides and anomaly detectors:

- [Detect streaming anomalies](../how-to/detect-streaming-anomalies.md): compare `random_cut_forest` and `half_space_trees`, configure `shingle_size` for sequence anomalies, and inspect `0`/`1` weight handling.
- [`half_space_trees`](#half_space_trees--streaming-half-space-trees-anomaly-detection): bounded-range mass-profile trees supporting arbitrary positive row weights.
- [Flag joint outliers](../how-to/flag-joint-outliers.md): parametric Mahalanobis distance with [`ew_cov`](covariance-and-moments.md#ew_cov--exponentially-weighted-moments) for unimodal streams.

## Where to go next

Return to [Models](../MODELS.md) for shared spec parameters, notation, and warm-up gates, or check [OUTPUTS.md](../OUTPUTS.md) for every field each model writes.

- [Regression models](regression.md) — ridge, RLS, lasso, Kalman filters, Huber, quantile, expectile, SGD, PA, FTRL, factorization machines, GLMs, Tobit censored regression, and isotonic calibration.
- [Forecasting, kernels, and trees](forecasting-and-trees.md) — Holt-Winters, AR, SARIMA, VAR with Granger tests, dynamic factors, kernel ridge, nearest neighbors, incremental trees, forests, rules, and bagging.
- [Covariance, moments, and dependence](covariance-and-moments.md) — EW covariance, streaming PCA, higher-order moments, wide screening, equicorrelation, block and spot realized covariance, audits, spectra, and nonlinear dependence.
- [Volatility, distributions, and sketches](volatility-and-distributions.md) — GARCH, DCC, realized jump tests, power variation, parametric densities, t-digest, and DDSketch.
- [Clustering and classification](clustering.md) — online clusters, Gaussian and naive Bayes classifiers, multinomial and ordinal regression, nearest neighbors, incremental trees, forests, bagging, and boosting.
- [Sequential tests and regimes](regimes.md) — changepoints, hidden Markov and Markov-switching regimes, sequential tests, and Hawkes processes.
