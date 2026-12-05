<!-- kind: how-to -->
# Choose a model

This how-to is for anyone about to write a
[spec](../GLOSSARY.md#the-model-bank-and-what-it-reads) (the description
of a model) who wants to know which of the forty-seven models to name in
it, and, for watching a stream for change, which model answers which
question.

## Prerequisites

These steps need the library and a question to put to a stream:

- rheon installed with Polars, and
  [Example data](../EXAMPLE-DATA.md) built. The examples read
  `df`, 400 rows a minute apart. In `df`, `y` is `1 + 2·x0 − x1` plus
  noise, and `ret`'s slope on `signal_a` is 0.8 on rows 0 to 199 and −0.8
  from row 200. Two examples make their own data.
- numpy, for the clustering and regimes examples.
- The question you want the stream to answer, such as *what will the
  target be?* or *has something changed?*

## Choose the family, then the model

**Choose the family by the question you are asking, then the model by what
your data need.** rheon's models fall into five families, and each
family answers one kind of question about a stream. Each model has an
entry in [MODELS.md](../MODELS.md): when to reach for it, its update equations,
its parameters, a recipe on data whose answer is known, and what it is
checked against. That page opens with the notation the update equations share.

1. **Find your question in the table, and read its family.**
2. **Start with the model the table names.**
3. **Change to another model of the family when your data match its
   case** in the last column.
4. **Look the model up in [MODELS.md](../MODELS.md)** for its parameters,
   and in its builder's reference page, such as the one for
   [`rheon.spec.ewridge`](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.ewridge), for its keywords and their defaults.

| your question | the family | start with | change to another when |
|---|---|---|---|
| what will the target be? | [Linear models](../MODELS.md#linear-models) | `ewridge` | the coefficients must be current at every row, not solved on a schedule (`rls`); the coefficients drift (`kalman`); some targets are wild (`huber`, `quantile`); a tail should weigh how far its rows lie ([`expectile`](predict-an-expectile.md)); few features matter (`lasso`, `ftrl`); learning a row must take O(k) time for `k` features (`sgd`, `pa`); the target is a count, a positive amount or a proportion ([`glm`](fit-a-generalized-linear-model.md), or `sgd` in O(k) time) or 0/1 (`ftrl`); you want a baseline with no features (`holt`); the target follows its own recent values ([`ar`](forecast-a-series-from-its-own-past.md)), or its own recent values, its past errors and a season, such as an hourly load with a daily cycle ([`sarima`](forecast-a-seasonal-series.md)); several targets follow each other's recent values, or the question is whether one leads another ([`vector_ar`](forecast-several-series-together.md), which tests it as Granger causality; `ar` when each follows only its own); the target only rises, or only falls, with one feature, as a calibrated probability does with its score ([`isotonic`](calibrate-a-score-with-isotonic-regression.md)); the target is a smooth nonlinear function of several features ([`krls`](fit-a-nonlinear-relation-with-kernel-ridge.md)); the target is nonlinear with feature interactions ([`hoeffding_tree_regressor`](grow-a-decision-tree-on-the-stream.md)) |
| how do these columns vary and move together? | [Moments and correlation](../MODELS.md#moments-and-correlation) | `ew_cov` | there are thousands of columns (`marginal`); you want nonlinear or rank dependence between features and targets — mutual information, Spearman's rho, Kendall's tau-b or Chatterjee's xi ([`dependence`](measure-dependence-a-correlation-misses.md)); one correlation must stand for a whole matrix (`deco`); the prices are noisy ticks (`rcov`); you want to know what the columns hold (`audit`); you want a column's skew, kurtosis, cumulants or autocorrelations at chosen lags (`ewm_moments`); you want how strong a cycle at a chosen period is, such as a daily rhythm in a load ([`spectral`](find-the-periods-in-a-series.md)); you want each return's variance forecast before it arrives ([`garch`](forecast-a-returns-variance.md)); you want what values each target is likely to take, from a fitted distribution: its quantiles, its expected shortfall and how surprising each row was ([`dist_fit`](fit-a-distribution-to-a-target.md)); you want the full correlation matrix of a few return series, moving every row ([`dcc`](forecast-the-correlation-between-returns.md)); you want how much a series moved and whether it jumped ([`realized`](measure-realized-variance-and-jumps.md)); you want the principal components of more columns than a covariance can be kept for (`pca`); you want a sum of powers of returns or of their kernel-weighted autocovariances, such as a realized kernel or a long-run variance, to compose a measure of your own (`power_variation`); you want a column's quantiles, uniform in rank, where its values sit near 0 ([`tdigest`](track-a-columns-quantiles.md)); you want a column's quantiles and tail means within 1% of the value, over a window or all rows ([`ddsketch`](track-a-columns-quantiles.md)) |
| which group does this row belong to? | [Clustering and classification](../MODELS.md#clustering-and-classification) | `kmeans` | the clusters differ in size, spread and orientation, and you want each row's probability of each and its log-density ([`gmm`](cluster-with-a-gaussian-mixture.md)); the clusters have any shape (`micro`); each row's class is known, to learn from (`ew_class` for Gaussian classes or [`hoeffding_tree_classifier`](grow-a-decision-tree-on-the-stream.md) for nonlinear class boundaries, each taking its `label=` column) |
| has something held, or changed? | [Sequential tests and regimes](../MODELS.md#sequential-tests-and-regimes) | `seqtest` | the correlations may have changed (`corrchange`); you want the regime's age (`bocpd`) or which regime it is (`hmm`); the rows are events that come in bursts ([`hawkes`](model-events-that-trigger-more-events.md)) |
| which action should this row take? | [Bandits and anomaly detection](../MODELS.md#bandits-and-anomaly-detection) | [`bandit`](choose-an-action-with-a-contextual-bandit.md) | (one model: choose its `policy`, LinUCB, Thompson sampling or epsilon-greedy) |
| is this row anomalous? | [Bandits and anomaly detection](../MODELS.md#bandits-and-anomaly-detection) | `half_space_trees` | the features' ranges are not known in advance, or a pattern over several consecutive rows matters (`random_cut_forest`) |

A model name linked in the table has a how-to of its own.

A spec's clock, grouping and warm-up mean the same whichever model it
names. Where a model takes a half-life, it is a half-life on the clock, as
[Time and decay](../explanation/time-and-decay.md) explains.
[OUTPUTS.md](../OUTPUTS.md) lists every field a model writes, and
[TESTING.md](../TESTING.md) what each is checked against.

## Predict a number with a linear model

**A linear model predicts a number, and a model whose coefficients drift
follows a relationship that breaks.** `ewridge`, with every row counted
the same, averages the two slopes of `ret` on `signal_a`. `kalman` follows
the new one, as far as the afternoon's noisier rows let it.

This code uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
common = dict(targets=["ret"], features=["signal_a"], clock="t", gap_cap=10.0)
specs = [
    rp.spec.ewridge("ridge", half_life=float("inf"), **common),                # every row counts the same
    rp.spec.kalman("kalman", half_life=50.0, coef_half_life=20.0, **common),   # a coefficient that may drift
]
bank = rp.ModelBank(specs)
bank.fit(df)                                         # learn every row, keep no output
for r in bank.coef().filter(pl.col("term") == "signal_a").iter_rows(named=True):
    print(f"{r['spec']}: slope at the last row {r['coef']:.2f}")
```

```text
ridge: slope at the last row 0.10
kalman: slope at the last row -0.66
```

## Track how columns move together

**A moments model tracks how columns vary and move together, and computes
each row's statistics from the rows before it.** So a row's correlation
can serve as a feature for that row without leaking the row's own values.
Here the correlation of `signal_a` and `ret` changes sign after the change
of slope at row 200.

This code uses `df` from [Example data](../EXAMPLE-DATA.md):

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

**A clustering model labels each row with its nearest cluster before
learning from the row, and moves the clusters as the stream runs.** Here
`kmeans` finds three clusters planted at (0, 0), (6, 0) and (0, 6). The
code makes its own points, since `df` has no clusters:

```python
import numpy as np

# 3,000 points around three planted centers, saved.
rng = np.random.default_rng(3)
centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])             # three clusters, planted
points = centers[rng.integers(0, 3, 3000)] + rng.standard_normal((3000, 2))
pl.DataFrame(points, schema=["a", "b"]).write_parquet("points.parquet")

# k-means over the file, and the centers it found.
clusters = rp.spec.kmeans("clusters", features=["a", "b"], n_clusters=3, half_life=float("inf"))
bank = rp.ModelBank([clusters])
bank.fit(pl.scan_parquet("points.parquet"))
found = bank.coef()["coef"].to_numpy().reshape(3, 2).round(1)       # one row of (a, b) per center
print("centers found:", sorted(found.tolist()))
```

```text
centers found: [[0.0, -0.1], [0.0, 6.0], [6.0, 0.0]]
```

## Detect changes and regimes

**`seqtest`, `corrchange`, `bocpd`, `hmm` and `hawkes` watch a stream for
change, and each answers its own question.** `seqtest`'s log wealth, `bocpd`'s `run_mode`,
`hmm`'s probabilities and `hawkes`'s intensities are read before their row
is learned from, as every
prediction is, so they can drive a decision on that row. `bocpd`'s
`p_change` and `corrchange`'s statistic include the row's own values, so
they flag a change at that row rather than ahead of it.
[REGIMES.md](../REGIMES.md) measures what each finds on streams whose
answer is known, and what it misses. Their update equations and parameters are
under [Sequential tests and
regimes](../MODELS.md#sequential-tests-and-regimes).

1. **Find your question in the table, and name its model in a spec.**
2. **Fit the spec, and read the field the table names on each row.**

| the question | the model | what it writes on each row |
|---|---|---|
| does a column tend to be positive, or does one spec predict closer than another? | [`seqtest`](../MODELS.md#seqtest--a-sequential-test-of-a-sign-by-betting) | the log wealth of a bet on each side; past `ln 20` is the 5% level, however often you look |
| have the correlations among these columns changed? | [`corrchange`](../MODELS.md#corrchange--has-the-correlation-structure-changed) | a test statistic, its critical value, and a flag where one passes the other |
| how long has the current regime lasted? | [`bocpd`](../MODELS.md#bocpd--how-long-has-this-regime-lasted) | `run_mode`, the most likely number of rows since the regime began |
| which regime is the stream in? | [`hmm`](../MODELS.md#hmm--which-regime-are-we-in) | the probability of each hidden state, and the most probable one |
| how fast are events coming, and how much does each add to the next? | [`hawkes`](../MODELS.md#hawkes--how-much-does-each-event-excite-the-next) | each node's intensity before the row's events, and the fit in `coef` |

**Read a regime's age from `bocpd`'s `run_mode`.** Its alarm, `p_change`,
scores each row on its own, so it barely moves when the spread grows 2.7
times: no single row of the wider regime is surprising enough on its own.

**Tell `hmm` that regimes last.** One return says little about which regime
it came from. A sticky `transition` matrix lets the filter weigh each row
against what the rows before it said. `transition_prior` gives the matrix
its weight: each of its rows counts as `transition_prior × n_components`
transitions, so `500.0` at two states counts as 1,000. [Keep `hmm` states on their
regimes](keep-hmm-states-on-their-regimes.md) sets the two.

This code makes two series whose returns take turns, 500 rows at a time,
between a calm regime and one 2.7 times as wide. It uses `rp.sim.regimes`,
which returns the regime each row was drawn in beside the rows. `bocpd`
dates each switch, and `hmm` says which regime each row is in:

```python
import polars as pl
from rheon import polars as rp

# Make the data, and save it with its truth.
sim = rp.sim.regimes(                                         # two series, and the regime each row was drawn in
    2, states=[0.3, 0.3], transition=[[0.0, 1.0], [1.0, 0.0]],   # the two regimes take turns, a block each
    n_blocks=6, rows_per_block=500,
    scale_state=[0.0, 1.0],                                   # regime 1's returns are e = 2.7 times as wide
    seed=3,
)
truth = sim["truth_rows"].select("t", regime="state")
sim["rows"].join(truth, on="t").write_parquet("regimes.parquet")
returns = pl.scan_parquet("regimes.parquet").with_columns(pl.col("x_1", "x_2").diff())   # from the levels

# One model dates each switch, the other names the regime.
age = rp.spec.bocpd("age", features=["x_1", "x_2"], hazard_rows=500.0)   # how long has this regime lasted?
which = rp.spec.hmm(                                          # which regime is this row in?
    "which", features=["x_1", "x_2"], n_components=2, half_life=float("inf"),
    precision_prior=1e-2, warm_rows=500,
    transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0,   # a regime lasts about 500 rows
)
out = returns.rheon.fit_predict([age, which]).collect().with_columns(
    began=pl.col("t") - pl.col("age").struct.field("run_mode"),   # the row the current regime began on
    guess=pl.col("which").struct.field("state"),
)
# Score both against the planted switches and regimes.
for switch in (500, 1000, 1500, 2000, 2500):
    began = out.filter(pl.col("t") == switch + 50)["began"][0]
    print(f"a switch at row {switch}: 50 rows later, bocpd dates the regime to row {began}")
predicted = out.filter(pl.col("t") >= 500)                    # hmm seeds its states from the first 500 rows
agree = (predicted["guess"] == predicted["regime"]).mean()    # its states are numbered as seeded, so read either way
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

Fifty rows after each switch, `bocpd` dates the new regime to within three
rows of the truth. Without `transition` and `transition_prior`, the filter
puts 58% of the rows in their true regime.

## Choose an action with a bandit

**A bandit recommends an action, an arm, on each row from the row's
features, and learns from a log of the arms taken and what each paid.**
`bandit` keeps one linear fit of the reward per arm and recommends the arm
whose score is highest, read before the row is learned. Its `policy` sets
how far it explores an arm it knows little of: `"linucb"`, the default,
adds a confidence bonus, `"lints"` draws the fit from its uncertainty, and
`"epsilon_greedy"` picks an arm at random with probability `epsilon` and
writes each row's probability in `p_arm`.

1. **Name the context columns in `features`, the logged arm's column in
   `arm`, every arm in `arms`, and the reward's column in `reward`.** A
   row whose arm or reward is null is scored and teaches nothing.
2. **Read `arm`, the recommended arm, and `score_<arm>`, each arm's score,
   on each row.**

This code makes a log in which each arm was picked at random, and arm `a`
pays more where `x0` is positive:

```python
import numpy as np

# A log of 4,000 offers, each arm picked at random: "a" pays 1 + x0 on average, "b" pays 1 - x0.
rng = np.random.default_rng(9)
n = 4_000
x0 = rng.standard_normal(n)
logged = rng.choice(["a", "b"], n)
reward = 1.0 + np.where(logged == "a", x0, -x0) + 0.5 * rng.standard_normal(n)
pl.DataFrame({"x0": x0, "offer": logged, "paid": reward}).write_parquet("offers.parquet")

# One linear fit of the reward per arm, and an arm recommended on each row before it is learned.
chooser = rp.spec.bandit("chooser", features=["x0"], arm="offer", arms=["a", "b"], reward="paid",
                         policy="linucb", half_life=float("inf"))
out = pl.scan_parquet("offers.parquet").rheon.fit_predict([chooser]).collect()

# How often the recommendation is the arm that pays more on average, by quarter of the log.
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

The recommendation is read from logged rewards alone, so it is only as good
as the log's coverage of each arm. A log whose arms were chosen by an
earlier policy, and not at random, favors the arms it chose.
[Choose an action with a contextual
bandit](choose-an-action-with-a-contextual-bandit.md) measures each
policy on the log and chooses an arm for a new row.

## Check the choice against a baseline

**Test whether the model you chose predicts closer than a simpler one,
with a sequential test you may read at any row.** Here `seqtest` asks
whether a regression on `x0` and `x1` predicts `y` closer than `holt`,
which reads only `y`'s own past. Its evidence passes the 5% level a few
dozen rows into `df`. [Compare two models](compare-two-models.md) gives
the other tests between two models.

1. **Fit the model you chose and a baseline in one bank.**
2. **Add a `seqtest` spec whose `a` and `b` name the two specs.**
3. **Read the first row where `log_e_a_<target>` reaches `ln 20`,** the
   5% level however often you look.

This code uses `df` from [Example data](../EXAMPLE-DATA.md):

```python
import math

# Two predictions of y, and a test between them.
common = dict(targets=["y"], clock="t", gap_cap=10.0, half_life=100.0)
specs = [
    rp.spec.ewridge("ridge", features=["x0", "x1"], **common),
    rp.spec.holt("holt", **common),                                    # y's own level and trend, no feature
    rp.spec.seqtest("closer", targets=["y"], a="ridge", b="holt"),     # does ridge predict closer?
]
out = df.rheon.fit_predict(specs)
passed = out["closer"].struct.field("log_e_a_y") >= math.log(20)    # the 5% level, however often you look
print(f"ridge predicts closer than holt at the 5% level from row {passed.arg_true()[0]}")
```

```text
ridge predicts closer than holt at the 5% level from row 48
```
