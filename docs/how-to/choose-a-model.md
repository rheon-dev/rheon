<!-- kind: how-to -->
# Choose a model

Pick which of rheon's sixty-six models belongs in a [spec](../GLOSSARY.md#the-model-bank-and-what-it-reads), and see which sequential detector answers each change-detection question.

## Prerequisites

Before you run the examples, make sure you have:

- rheon installed with Polars, and [Example data](../EXAMPLE-DATA.md) built. The first two examples and the final comparison use `df`, a 400-row stream spaced one minute apart. In `df`, `y` equals `1 + 2·x0 − x1` plus noise, while `ret`'s slope on `signal_a` flips from 0.8 on rows 0 to 199 to −0.8 from row 200 onward. The remaining examples generate their own data.
- NumPy installed for the clustering, regime, and bandit examples.
- The question you want the stream to answer, such as *what will the target be?* or *has something changed?*

## Choose the family, then the model

**Match your question to a model family, then pick the model that fits your data.** rheon organizes its sixty-six models into seven families. Every model has a full reference entry in [MODELS.md](../MODELS.md) covering when to use it, its equations, its parameters, a runnable recipe on synthetic data, and the reference library it is tested against.

```mermaid
flowchart TD
    Q["Primary stream question"] -->|"Linear, robust, GLM, or monotone target"| REG["Regression models"]
    Q -->|"Own past, kernels, or trees"| FT["Forecasting, kernels, and trees"]
    Q -->|"Moments, covariance, cycles, dependence"| CM["Covariance, moments, and dependence"]
    Q -->|"Volatility, distributions, quantiles"| VD["Volatility, distributions, and sketches"]
    Q -->|"Assign clusters or classes"| C["Clustering and classification"]
    Q -->|"Detect changes or regimes"| R["Sequential tests and regimes"]
    Q -->|"Pick actions or flag anomalies"| B["Bandits and anomaly detection"]

    REG --> REG1["Standard or drifting: ewridge, rls, kalman"]
    REG --> REG2["Outliers, tails, counts, censored, monotone: huber, quantile, expectile, glm, tobit, isotonic"]
    REG --> REG3["Sparse or O(k) steps: lasso, ftrl, sgd, pa"]
    REG --> REG4["Products of features: fm"]

    FT --> FT1["Own past: holt, ar, sarima, vector_ar, dynamic_factor"]
    FT --> FT2["Nonlinear: krls, knn_regressor, hoeffding_tree_regressor, amf_regressor, hat_regressor, sgt_regressor, amrules, arf_regressor, online_bagging_regressor"]

    CM --> CM1["Moments & wide screening: ew_cov, pca, ewm_moments, marginal, deco, audit"]
    CM --> CM2["Ticks, cycles, dependence: rcov, spectral, dependence"]

    VD --> VD1["Volatility & jumps: garch, dcc, realized, power_variation"]
    VD --> VD2["Distributions & sketches: dist_fit, tdigest, ddsketch"]

    C --> C1["Unsupervised: kmeans, gmm, micro"]
    C --> C2["Supervised (label=): ew_class, hoeffding_tree_classifier, amf_classifier, hat_classifier, sgt_classifier, arf_classifier, knn_classifier, multinomial, ordinal, online_bagging_classifier, online_boosting_classifier"]

    R --> R1["seqtest, corrchange, bocpd, hmm, hawkes"]

    B --> B1["Logged rewards: bandit"]
    B --> B2["Unusual rows: half_space_trees, random_cut_forest"]
```

1. **Find your question in the family router** and start with its default model.
2. **Switch to a specialized model in the family tables** when your target, features, or runtime budget match that row's condition.
3. **Check parameter details and defaults** in [MODELS.md](../MODELS.md) and in each builder's API reference, such as [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge).
4. **Verify your pick against a simpler baseline** with `seqtest` or `rp.eval` before adopting a more complex model.

| your question | family | start with | switch when |
|---|---|---|---|
| What will the target be from features? | [Regression models](../models/regression.md) | `ewridge` | coefficients drift (`kalman`), targets have outliers (`huber`), you need quantiles/expectiles/counts/monotone curves, or `O(k)` steps (`sgd`, `pa`, `ftrl`), or products of features too many to fit one weight each (`fm`) |
| What will the target be from its own past, kernels, or trees? | [Forecasting, kernels, and trees](../models/forecasting-and-trees.md) | `holt` / `ar` | the series has repeating seasons (`sarima`), several series interact (`vector_ar`) or share a few drivers (`dynamic_factor`), or the relation is nonlinear (`krls`, `hoeffding_tree_regressor`, `amf_regressor`, `sgt_regressor`), or drifts (`hat_regressor`) |
| How do columns vary, cycle, and move together? | [Covariance, moments, and dependence](../models/covariance-and-moments.md) | `ew_cov` | you have thousands of columns (`pca`, `marginal`), nonlinear rank dependence (`dependence`), noisy ticks (`rcov`), cycles (`spectral`), or column profiling (`audit`) |
| How volatile is the stream, or what distribution and quantiles does it follow? | [Volatility, distributions, and sketches](../models/volatility-and-distributions.md) | `garch` / `tdigest` | correlations move (`dcc`), you measure realized jumps (`realized`, `power_variation`), parametric tails (`dist_fit`), or relative-error quantiles (`ddsketch`) |
| Which cluster or class does this row belong to? | [Clustering and classification](../models/clustering.md) | `kmeans` / `ew_class` | clusters differ in spread and orientation (`gmm`), have arbitrary shapes (`micro`), or classes have nonlinear boundaries (`hoeffding_tree_classifier`, `amf_classifier`, `sgt_classifier`), or move over time (`hat_classifier`, `arf_classifier`) |
| Has something held, or changed? | [Sequential tests and regimes](../models/regimes.md) | `seqtest` | correlations shift (`corrchange`), you need regime age (`bocpd`), hidden states (`hmm`), or self-exciting event bursts ([`hawkes`](model-events-that-trigger-more-events.md)) |
| Which action should this row take? | [Bandits and anomaly detection](../models/bandits-anomalies.md) | [`bandit`](choose-an-action-with-a-contextual-bandit.md) | choose its `policy`: `"linucb"` (default), `"lints"`, or `"epsilon_greedy"` |
| Is this row anomalous? | [Bandits and anomaly detection](../models/bandits-anomalies.md) | `half_space_trees` | feature ranges shift continuously over time, or multi-row temporal patterns matter (`random_cut_forest`) |

### Regression, forecasting, kernel, and tree models

Start with `ewridge` for feature-driven numeric targets ([Regression models](../models/regression.md)), or `holt` and `ar` when forecasting from a series' own past ([Forecasting, kernels, and trees](../models/forecasting-and-trees.md)). A linked model name opens its dedicated how-to:

| model | pick it when |
|---|---|
| `ewridge` | default linear regression: exponentially weighted ridge solved on a schedule from running sums |
| `rls` | recursive least squares: coefficients must be solved exactly on every row, not on a schedule |
| `kalman` | coefficients drift over time, or you need state-space filtering and multi-step predictions |
| `huber` | targets contain outliers or heavy tails that pull squared error off course |
| `quantile` | you want a conditional quantile (such as the median or 95th percentile) rather than the mean |
| [`expectile`](predict-an-expectile.md) | you want a tail level that weights how far observations sit past the cut |
| `lasso` | only a subset of features matter and you want sparse coefficients along a penalty path |
| `ftrl` | sparse high-dimensional linear regression or 0/1 classification with L1 and L2 penalties |
| `sgd` | learning each row must run in O(k) time for `k` features (supports squared, Huber, and Poisson losses) |
| `pa` | passive-aggressive regression in O(k) time that moves coefficients only when a row misses its margin |
| `fm` | the target depends on products of features, as a rating on a user and an item, and the pairs are too many to fit one weight each (a factorization machine; `fields` for the field-aware form) |
| [`glm`](fit-a-generalized-linear-model.md) | the target is a count, positive amount, proportion, zero-inflated total, overdispersed count, or hazard exposure (six families, optional `offset` / `exposure`; use `sgd` for O(k) steps) |
| `tobit` | the target piles up at a limit (zero spending, a detection limit, a capped score), so a least-squares fit is pulled toward the limit |
| `holt` | a feature-free baseline tracking level, trend, optional trend damping, and optional additive or multiplicative seasons |
| [`ar`](forecast-a-series-from-its-own-past.md) | the target follows its own recent lagged values |
| [`sarima`](forecast-a-seasonal-series.md) | the target follows its own recent values, past residuals, and a repeating season (such as hourly load with a daily cycle) |
| [`vector_ar`](forecast-several-series-together.md) | several targets follow each other's recent values, or you want Granger causality tests for which series leads (`ar` when each series depends only on its own past) |
| [`isotonic`](calibrate-a-score-with-isotonic-regression.md) | the target only rises, or only falls, with one feature (such as calibrating a classifier score into a probability) |
| [`krls`](fit-a-nonlinear-relation-with-kernel-ridge.md) | the target is a smooth nonlinear function of a handful of features |
| [`hoeffding_tree_regressor`](grow-a-decision-tree-on-the-stream.md) | the target is nonlinear with threshold splits and feature interactions |
| `amf_regressor` | the target is nonlinear and smooth, and you want the depth chosen by the data rather than a split test |
| `hat_regressor` | the target is nonlinear and its relationship to the features changes abruptly, so a tree must replace its stale branches |
| `sgt_regressor` | the target is nonlinear and you want each split, and each step of a leaf, made by a test of the squared loss itself |
| `knn_regressor` | the target is a local nonlinear function of a few features and the estimate should follow the last rows of a window, by its nearest neighbors or an interpolant through them |
| `amrules` | the target is nonlinear and you want the fit as readable rules, each a conjunction of thresholds with its own model |
| `arf_regressor` | the target is nonlinear and its form changes abruptly, and you want a forest's average rather than one tree |
| `online_bagging_regressor` | a regression model you already use should be steadier, or should follow a relation that moves: copies on Poisson resamples, each replaced on drift |
| `dynamic_factor` | many series move together because of a few unobserved drivers, and you want each series predicted from them or the drivers themselves |

### Covariance, moments, volatility, and quantile models

Start with `ew_cov` for streaming means, variances, covariances, and correlations ([Covariance, moments, and dependence](../models/covariance-and-moments.md)), or `garch` and `tdigest` for volatility, distributions, and quantiles ([Volatility, distributions, and sketches](../models/volatility-and-distributions.md)):

| model | pick it when |
|---|---|
| `ew_cov` | default streaming moments: exponentially weighted means, variances, covariances, and correlations |
| `pca` | principal components across more columns than a full covariance matrix can hold |
| `marginal` | thousands of columns screened one feature against one target at a time |
| [`dependence`](measure-dependence-a-correlation-misses.md) | nonlinear or rank dependence between features and targets: mutual information, Spearman's rho, Kendall's tau-b, or Chatterjee's xi |
| `deco` | one average equicorrelation representing an entire correlation matrix |
| `rcov` | covariance from noisy asynchronous prices and ticks, per block or at every row |
| `audit` | data-quality profiling of what each column holds (missingness, sentinels, drift, and tails) |
| `ewm_moments` | higher moments of a column: skew, kurtosis, cumulants, or autocorrelations at chosen lags |
| [`spectral`](find-the-periods-in-a-series.md) | cycle strength at chosen periods, such as a daily rhythm in load |
| [`garch`](forecast-a-returns-variance.md) | conditional variance predicted before each return arrives |
| [`dist_fit`](fit-a-distribution-to-a-target.md) | a fitted parametric distribution giving quantiles, expected shortfall, and per-row surprise |
| [`dcc`](forecast-the-correlation-between-returns.md) | a dynamic full correlation matrix across a few return series that moves on every row |
| [`realized`](measure-realized-variance-and-jumps.md) | realized variance and whether a series experienced jumps |
| `power_variation` | sums of powers of returns or kernel-weighted autocovariances (such as realized kernels or long-run variance) |
| [`tdigest`](track-a-columns-quantiles.md) | streaming quantiles uniform in rank, accurate near the extremes and values near 0 |
| [`ddsketch`](track-a-columns-quantiles.md) | streaming quantiles and tail means within 1% relative value error, over a window or all rows |

### Clustering, classification, bandits, and anomaly models

Pick unsupervised clustering when rows arrive without classes, classification when classes are observed in `label=`, bandits for logged action rewards, and anomaly detectors to flag unusual rows:

| model | pick it when |
|---|---|
| `kmeans` | spherical clusters tracked online by nearest centroid |
| [`gmm`](cluster-with-a-gaussian-mixture.md) | clusters with different sizes, spreads, and orientations, outputting class probabilities and log-density |
| `micro` | arbitrarily shaped clusters built from online micro-clusters |
| `ew_class` | supervised classification with posterior predictive Student-t Gaussian classes (QDA, LDA, Gaussian naive Bayes) or discrete naive Bayes over counts, indicators, or categories (`likelihood=`; reads `label=`) |
| [`hoeffding_tree_classifier`](grow-a-decision-tree-on-the-stream.md) | supervised classification with nonlinear decision boundaries and interactions (reads `label=`) |
| `amf_classifier` | supervised classification with calibrated probabilities from the first rows and nonlinear boundaries (reads `label=`) |
| `hat_classifier` | supervised classification whose class boundaries move over the stream, so a tree must replace its stale branches (reads `label=`) |
| `sgt_classifier` | supervised classification where you want each split, and each step of a leaf, made by a test of the log-loss itself (reads `label=`) |
| `arf_classifier` | supervised classification whose class boundaries move over the stream, voted by a forest of trees each replaced on drift (reads `label=`) |
| `knn_classifier` | supervised classification by the nearest neighbors in a window, for boundaries of any shape that move as fast as the window turns over (reads `label=`) |
| `multinomial` | supervised classification whose log-odds are linear in the features, with coefficients to read, as statsmodels' `MNLogit` (reads `label=`) |
| `ordinal` | the classes have an order but no distance between them, as ratings, grades or size bands: one set of slopes moves a row along a latent scale and ordered thresholds cut it into the classes (a cumulative-link model; reads `label=`) |
| `online_bagging_classifier` | a classifier you already use should be steadier, or follow class boundaries that move: copies on Poisson resamples, each replaced on drift, the pool calibrated (reads `label=`) |
| `online_boosting_classifier` | a classifier you already use underfits: copies that each learn the rows the earlier ones missed, the vote calibrated (reads `label=`) |
| [`bandit`](choose-an-action-with-a-contextual-bandit.md) | contextual action selection from logged arms and rewards (`"linucb"`, `"lints"`, or `"epsilon_greedy"`) |
| `half_space_trees` | fast streaming anomaly detection with explicit `limits` or bounds learned from the opening window |
| `random_cut_forest` | streaming anomaly detection when feature ranges drift over time or multi-row patterns matter |

Shared parameters (`clock`, `group`, `half_life`, and warm-up gates) behave identically across every model. Wherever a model takes `half_life`, decay runs along the clock ([Time and decay](../explanation/time-and-decay.md)). See [OUTPUTS.md](../OUTPUTS.md) for every output field each model writes, and [TESTING.md](../TESTING.md) for what each model is checked against.

## Predict a number with a linear model

**Static ridge averages across a slope break, while `kalman` tracks the shift.** With `half_life=float("inf")`, `ewridge` weights every row equally and blends the two slopes of `ret` on `signal_a`. With `coef_half_life=20.0`, `kalman` lets the slope drift and follows the afternoon reversal as closely as the noise allows.

This example uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
common = dict(targets=["ret"], features=["signal_a"], clock="t", gap_cap=10.0)
specs = [
    rp.spec.ewridge("ridge", half_life=float("inf"), **common),                # equal weight on every row
    rp.spec.kalman("kalman", half_life=50.0, coef_half_life=20.0, **common),   # allows the slope to drift
]
bank = rp.ModelBank(specs)
bank.fit(df)                                         # fit every row without materializing per-row output
for r in bank.coef().filter(pl.col("term") == "signal_a").iter_rows(named=True):
    print(f"{r['spec']}: slope at the last row {r['coef']:.2f}")
```

```text
ridge: slope at the last row 0.10
kalman: slope at the last row -0.66
```

## Track how columns move together

**Moments models compute every row's variance, covariance, or correlation strictly from prior rows.** You can feed a streaming correlation directly into another model as a feature without leaking the current row's values. On `df`, the correlation between `signal_a` and `ret` flips sign after the slope breaks at row 200.

This example uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
moves = rp.spec.ew_cov("moves", features=["signal_a", "ret"], clock="t", gap_cap=10.0,
                       half_life=50.0, stats=["corr"])
corr = df.rheon.fit_predict([moves])["moves"].struct.field("corr_signal_a_ret")
print(f"corr(signal_a, ret) at row 199: {corr[199]:.2f}, at row 399: {corr[399]:.2f}")
```

```text
corr(signal_a, ret) at row 199: 0.41, at row 399: -0.33
```

## Label rows by their cluster

**Clustering models assign each row to its nearest cluster before learning from it, then shift centers as new rows arrive.** Here `kmeans` recovers three clusters planted at (0, 0), (6, 0), and (0, 6) on a synthetic Parquet stream of 3,000 points:

```python
import numpy as np

# Generate 3,000 points around three planted centers and write them to Parquet.
rng = np.random.default_rng(3)
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])             # three planted centers
points = centers[rng.integers(0, 3, 3000)] + rng.standard_normal((3000, 2))
pl.DataFrame(points, schema=["a", "b"]).write_parquet("points.parquet")

# Fit online k-means lazily over the Parquet file and inspect recovered centers.
clusters = rp.spec.kmeans("clusters", features=["a", "b"], n_clusters=3, half_life=float("inf"))
bank = rp.ModelBank([clusters])
bank.fit(pl.scan_parquet("points.parquet"))
found = bank.coef()["coef"].to_numpy().reshape(3, 2).round(1)       # one (a, b) pair per cluster center
print("centers found:", sorted(found.tolist()))
```

```text
centers found: [[0.0, -0.1], [0.0, 6.0], [6.0, 0.0]]
```

## Detect changes and regimes

**Five models monitor streams for structural change, each answering a different question.** `seqtest`'s log wealth, `bocpd`'s `run_mode`, `hmm`'s state probabilities, and `hawkes`'s intensities are computed before learning the current row, so they can drive live decisions on that row. By contrast, `bocpd`'s `p_change` and `corrchange`'s statistic include the current row so they flag a break the instant it arrives. See [REGIMES.md](../REGIMES.md) for measured detection rates on synthetic streams and [Sequential tests and regimes](../models/regimes.md) for equations and parameters.

1. **Match your monitoring question in the table** and construct that spec.
2. **Fit the spec and inspect the listed output field on each row.**

| question | model | per-row output |
|---|---|---|
| Does a column tend to be positive, or does one spec predict closer than another? | [`seqtest`](../models/regimes.md#seqtest--a-sequential-test-of-a-sign-by-betting) | log wealth of a bet on each side; crossing `ln 20` is significant at the 5% level at any stopping time |
| Have the correlations among these columns changed? | [`corrchange`](../models/regimes.md#corrchange--has-the-correlation-structure-changed) | test statistic, critical value, and boolean flag where the statistic crosses the threshold |
| How long has the current regime lasted? | [`bocpd`](../models/regimes.md#bocpd--how-long-has-this-regime-lasted) | `run_mode`, the most likely number of rows since the current regime started |
| Which regime is the stream in right now? | [`hmm`](../models/regimes.md#hmm--which-regime-are-we-in) | probability of each hidden state and the most probable state |
| How fast are events arriving, and how strongly do they trigger more events? | [`hawkes`](../models/regimes.md#hawkes--how-much-does-each-event-excite-the-next) ([how-to](model-events-that-trigger-more-events.md)) | each node's intensity before the row's events, plus fitted parameters in `coef` |

**Use `bocpd`'s `run_mode` rather than `p_change` to spot volatility shifts.** Because `p_change` evaluates each row in isolation, a 2.7× jump in spread barely moves it. No single draw from the wider regime is extreme enough alone.

**Give `hmm` a sticky `transition` matrix when regimes persist.** A single return carries weak evidence about which regime generated it. Setting `transition` and `transition_prior` anchors the filter across consecutive rows: each row of the transition matrix counts as `transition_prior × n_components` transitions (`500.0` across two states equals 1,000 transitions). See [Keep `hmm` states on their regimes](keep-hmm-states-on-their-regimes.md) for tuning guidance.

This example uses `rp.sim.regimes` to generate two return series alternating every 500 rows between a calm regime and a 2.7× wider regime, then runs `bocpd` and `hmm` together in one pass:

```python
import polars as pl
from rheon import polars as rp

# Simulate two series alternating every 500 rows between calm and 2.7x wider regimes.
sim = rp.sim.regimes(                                         # returns rows alongside ground-truth regimes
    2, states=[0.3, 0.3], transition=[[0.0, 1.0], [1.0, 0.0]],   # strict alternation across blocks
    n_blocks=6, rows_per_block=500,
    scale_state=[0.0, 1.0],                                   # regime 1 scale is e = 2.7x regime 0
    seed=3,
)
truth = sim["truth_rows"].select("t", regime="state")
sim["rows"].join(truth, on="t").write_parquet("regimes.parquet")
returns = pl.scan_parquet("regimes.parquet").with_columns(pl.col("x_1", "x_2").diff())   # first differences

# Pair bocpd (regime age) with hmm (active regime) in one streaming bank.
age = rp.spec.bocpd("age", features=["x_1", "x_2"], hazard_rows=500.0)   # prior mean regime length: 500 rows
which = rp.spec.hmm(                                          # two-state Gaussian HMM
    "which", features=["x_1", "x_2"], n_components=2, half_life=float("inf"),
    precision_prior=1e-2, warm_rows=500,
    transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0,   # sticky transitions (~500-row regimes)
)
out = returns.rheon.fit_predict([age, which]).collect().with_columns(
    began=pl.col("t") - pl.col("age").struct.field("run_mode"),   # estimated start row of current regime
    guess=pl.col("which").struct.field("state"),
)
# Compare estimated switch dates and regime classifications against planted truth.
for switch in (500, 1000, 1500, 2000, 2500):
    began = out.filter(pl.col("t") == switch + 50)["began"][0]
    print(f"a switch at row {switch}: 50 rows later, bocpd dates the regime to row {began}")
predicted = out.filter(pl.col("t") >= 500)                    # evaluate after hmm's 500-row seeding period
agree = (predicted["guess"] == predicted["regime"]).mean()    # hidden state IDs are arbitrary up to permutation
print(f"hmm puts {max(agree, 1 - agree):.0%} of the rows after seeding in their true regime")
```

```text
a switch at row 500: 50 rows later, bocpd dates the regime to row 497
a switch at row 1000: 50 rows later, bocpd dates the regime to row 1000
a switch at row 1500: 50 rows later, bocpd dates the regime to row 1501
a switch at row 2000: 50 rows later, bocpd dates the regime to row 1998
a switch at row 2500: 50 rows later, bocpd dates the regime to row 2501
hmm puts 93% of the rows after seeding in their true regime
```

Fifty rows after each switch, `bocpd` dates the regime boundary within three rows of the truth, and `hmm` classifies 93% of post-seeding rows accurately. Without `transition` and `transition_prior`, `hmm` drops to 58% accuracy.

## Choose an action with a bandit

**`bandit` recommends one action (arm) per row from context features, learning online from logged actions and rewards.** It maintains a separate linear reward model per arm and picks the highest-scoring arm before learning the row. Its `policy` sets exploration: `"linucb"` (default) adds an upper confidence bound, and `"lints"` samples coefficients from each arm's posterior. Under `"epsilon_greedy"`, it picks a random arm with probability `epsilon` and logs the chosen arm's probability in `p_arm`.

1. **Map your log columns to `features`, `arm`, `arms`, and `reward`.** When `arm` or `reward` is null, the bandit still recommends an arm without learning from that row.
2. **Read `arm` for the recommended action and `score_<arm>` for each arm's estimated score.**

This example simulates 4,000 random offers where arm `a` yields more reward when `x0 > 0` and arm `b` yields more otherwise:

```python
import numpy as np

# Simulate 4,000 random offers: arm "a" averages 1 + x0 reward, arm "b" averages 1 - x0.
rng = np.random.default_rng(9)
n = 4_000
x0 = rng.standard_normal(n)
logged = rng.choice(["a", "b"], n)
reward = 1.0 + np.where(logged == "a", x0, -x0) + 0.5 * rng.standard_normal(n)
pl.DataFrame({"x0": x0, "offer": logged, "paid": reward}).write_parquet("offers.parquet")

# Fit a LinUCB contextual bandit lazily over the logged offers.
chooser = rp.spec.bandit("chooser", features=["x0"], arm="offer", arms=["a", "b"], reward="paid",
                         policy="linucb", half_life=float("inf"))
out = pl.scan_parquet("offers.parquet").rheon.fit_predict([chooser]).collect()

# Measure how often the bandit recommends the higher-reward arm in each 1,000-row quarter.
best = pl.when(pl.col("x0") > 0).then(pl.lit("a")).otherwise(pl.lit("b"))
right = out.with_row_index("row").select(
    quarter=pl.col("row") // 1_000,
    right=pl.col("chooser").struct.field("arm").cast(pl.String) == best,
)
for quarter, share in right.group_by("quarter").agg(pl.col("right").mean()).sort("quarter").iter_rows():
    print(f"rows {quarter * 1_000:>5} to {quarter * 1_000 + 999}: the better arm recommended on {share:.1%}")
```

```text
rows     0 to 999: the better arm recommended on 99.2%
rows  1000 to 1999: the better arm recommended on 99.9%
rows  2000 to 2999: the better arm recommended on 100.0%
rows  3000 to 3999: the better arm recommended on 100.0%
```

Offline bandit learning depends on log coverage: if a non-random logging policy favored one arm, arms it rarely picked carry higher uncertainty. See [Choose an action with a contextual bandit](choose-an-action-with-a-contextual-bandit.md) to evaluate policies by replay and serve recommendations on new rows.

## Key parameters

Shared spec keywords govern decay, grouping, warm-up readiness, and diagnostics across nearly every model family:

| parameter | default | effect |
|---|---|---|
| `half_life` | required on decaying models (`float("inf")` turns decay off) | sets how fast older rows fade along the clock, or accepts a list for a multi-half-life grid |
| `clock`, `gap_cap` | `None` (one clock unit per row); `gap_cap` required with `clock` | measures decay in elapsed time or volume and caps how much a quiet gap can decay state |
| `group` | `None` (single stream) | fits an independent model state and clock per group key |
| `min_weight`, `max_error_inflation` | model-specific (see [Warm-up gates](../MODELS.md#warm-up-gates)) | withholds predictions until enough weight and low enough estimation noise accumulate |
| `standardize` | `True` on `sgd` and `pa`; `False` on other models that accept it | scales features online before applying penalties or gradient steps |
| `coef_every`, `emit_*` | `None` / `False` | controls coefficient emission cadence and opt-in diagnostics such as standard errors, metrics, and breaks |

## When to use something else

Several models solve overlapping tasks with different speed, state, or statistical trade-offs. Use these six common decision forks as quick rules, or see [Comparing overlapping models](../MODELS.md#comparing-overlapping-models) for all twelve overlapping groups:

| starting model | stay with it when | switch when |
|---|---|---|
| [`ewridge`](../models/regression.md#ewridge--exponentially-weighted-ridge-regression) | scheduled solves or a `ridge`/`half_life` grid over running sums fits your speed budget | coefficients must solve exactly on every row (`rls`), or slopes drift as random walks (`kalman`) |
| [`huber`](../models/regression.md#huber--robust-regression) | you want a conditional mean that resists target outliers | you need a conditional percentile (`quantile`) or an asymmetric magnitude-weighted tail (`expectile`) |
| [`glm`](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) | targets are counts, positive amounts, or proportions needing exact IRLS Newton steps | you need O(k) steps across wide features (`sgd` with `loss="poisson"` or `"logistic"`), or state-space filtering (`kalman` with `family=`) |
| [`krls`](../models/forecasting-and-trees.md#krls--online-kernel-regression) | the target is a smooth nonlinear function of a few features | interactions follow sharp threshold splits (`hoeffding_tree_regressor`), or spline basis columns with linear weights suffice (`ewridge` + `rp.ops.natural_spline`) |
| [`bocpd`](../models/regimes.md#bocpd--how-long-has-this-regime-lasted) | you need regime run length without fixing a finite set of states | the stream switches among recurring latent regimes (`hmm`), correlations shift (`corrchange`), or you need an anytime-valid sign test (`seqtest`) |
| [`ew_cov`](../models/covariance-and-moments.md#ew_cov--exponentially-weighted-moments) (`mahal`) | normal rows form one elliptical cloud and Mahalanobis distance separates outliers | normal rows are multimodal with known bounds (`half_space_trees`), or bounds are unknown or anomalies span multi-row sequences (`random_cut_forest`) |

## Check the choice against a baseline

**Verify that your chosen model beats a simpler baseline using `seqtest`, which remains valid at any stopping time.** Here `seqtest` compares a linear regression on `x0` and `x1` against a feature-free `holt` baseline on `df`, crossing the 5% threshold at row 48. Note that `seqtest` refuses specs with formula targets. Compute forward targets upfront with `rp.stream.with_windows` before comparing them. See [Compare two models](compare-two-models.md) for additional model comparison tests.

1. **Place your chosen model and a baseline spec in the same model bank.**
2. **Add a `seqtest` spec with `a` and `b` set to the two spec names.**
3. **Check the first row where `log_e_a_<target>` reaches `ln 20`** (the 5% significance level, valid whenever you inspect it).

This example uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
import math

# Fit ridge and Holt in the same bank and run a sequential test between their errors.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=100.0)
specs = [
    rp.spec.ewridge("ridge", features=["x0", "x1"], **common),
    rp.spec.holt("holt", **common),                                    # feature-free level and trend baseline
    rp.spec.seqtest("closer", targets=["y"], a="ridge", b="holt"),     # tests whether ridge beats holt
]
out = df.rheon.fit_predict(specs)
passed = out["closer"].struct.field("log_e_a_y") >= math.log(20)    # always-valid 5% threshold
print(f"ridge predicts closer than holt at the 5% level from row {passed.arg_true()[0]}")
```

```text
ridge predicts closer than holt at the 5% level from row 48
```

Check these common warning signs when validating your candidate model against a baseline:

| what you see | what it means | what to do |
|---|---|---|
| `log_e_a_<target>` stays below `ln 20` | the candidate has not beaten the baseline with 5% anytime-valid confidence | keep the simpler baseline, adjust `half_life`, or test a richer feature set before switching models |
| predictions stay null longer than expected | a warm-up gate (`min_weight`, `min_settled_frac`, or `max_error_inflation`) is withholding output | inspect `withheld_reason` and `weight_sum` ([Decide when a model is ready](decide-when-a-model-is-ready.md)) |
| `ewridge` lags behind a sudden slope reversal | static or slow decay blends pre-break and post-break slopes | shorten `half_life`, switch to `kalman` with `coef_half_life`, or pair with a break detector |
| `hmm` flips states on individual noisy rows | transition priors are too weak to hold persistent regimes | set a sticky `transition` matrix and increase `transition_prior` ([Keep `hmm` states on their regimes](keep-hmm-states-on-their-regimes.md)) |
| `seqtest` refuses a spec with a formula target | `seqtest` reads realized target columns directly | compute forward targets upfront with `rp.stream.with_windows` before comparing specs |

When you want to compare a full grid of `half_life` and `ridge` values automatically rather than testing two hand-picked specs, switch to [Choose among a grid online](choose-among-a-grid-online.md).

## Next steps

Extend your model selection workflow with these related guides:

- [Comparing overlapping models](../MODELS.md#comparing-overlapping-models) — review all twelve overlapping model groups and their exact switch criteria.
- [Compare two models](compare-two-models.md) — run sequential and block-level comparisons between competing specs.
- [Choose among a grid online](choose-among-a-grid-online.md) — select or average across `half_life` and `ridge` grids in one pass.
- [OUTPUTS.md](../OUTPUTS.md) — look up every output column field produced by your chosen model.
