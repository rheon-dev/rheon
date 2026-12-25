<!-- kind: how-to -->
# Keep `hmm` states on their regimes

Keep streaming hidden Markov model (`hmm`) states locked onto true data regimes instead of flipping on noise or getting hijacked by isolated outliers. Supply a sticky transition prior when regimes persist, refine past regime estimates with `smooth_lag`, and guard state means against extreme spikes.

## Prerequisites

Prepare the environment, stream, and base `hmm` settings before tuning regime tracking:

- rheon installed with Polars, plus NumPy to generate the third recipe's data.
- A clock-ordered Parquet file of numeric [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns scanned with `pl.scan_parquet`.
- An [`hmm`](../models/regimes.md#hmm--which-regime-are-we-in) spec setting `n_components` and a small `precision_prior` ridge (in squared feature units). Under the default `covariance_type = "full"`, `"diag"`, or `"spherical"` (one variance per state), a learning model pulls each state's covariance toward the pooled within-state covariance with weight `prior_rows`. It falls back to `precision_prior` only when every feature's pooled variance is `0`. Pass `covariance_prior` and `covariance_weight` for hmmlearn's conjugate prior instead.
- A rough estimate of expected regime duration in rows.

## Tell the filter that regimes last

When individual observations carry weak regime evidence—such as volatility shifts where returns share mean zero—the filter relies on its transition matrix to carry information across consecutive rows. A sticky transition prior favors remaining in the active state so noise on one row does not cause rapid state chatter.

1. **Pass a diagonally dominant `transition=` matrix,** flattened row by row. For regimes averaging ~500 rows (leaving probability `0.002` per row), set `[0.998, 0.002, 0.002, 0.998]`.
2. **Set `transition_prior=` to weight that prior,** such as `500.0`. `transition_prior` is a pseudo-count per cell: with `transition` supplied, each row of the matrix starts with weight `transition_prior × n_components` (`1,000` transitions per row for two states at `500.0`). The learned transition matrix starts there and adapts gradually as observations accumulate.
3. **Pass the specs to `rheon.fit_predict(specs)`.**
4. **Run the query with `collect()`.**
5. **Inspect `state` on each row.** State indices follow seeding order, so map indices to regime names using a known stretch.

This example builds the alternating-volatility stream from [Detect changes and regimes](choose-a-model.md#detect-changes-and-regimes) (two series switching every 500 rows between calm and `2.7×` wider returns via `rp.sim.regimes`) and compares the default prior against a sticky prior:

```python
import polars as pl
from rheon import polars as rp

# Simulate two series switching every 500 rows between calm and 2.7x higher volatility.
sim = rp.sim.regimes(
    2, states=[0.3, 0.3], transition=[[0.0, 1.0], [1.0, 0.0]],
    n_blocks=6, rows_per_block=500,
    scale_state=[0.0, 1.0],                                   # regime 1 volatility scales by exp(1) = 2.7x
    seed=3,
)
truth = sim["truth_rows"].select("t", regime="state")
sim["rows"].join(truth, on="t").write_parquet("regimes.parquet")
returns = pl.scan_parquet("regimes.parquet").with_columns(pl.col("x_1", "x_2").diff())   # convert levels to returns

# 1 and 2. Compare the default transition prior against a sticky 500-row prior.
common = dict(features=["x_1", "x_2"], n_components=2, half_life=float("inf"), precision_prior=1e-2, warm_rows=500)
specs = [
    rp.spec.hmm("default", **common),
    rp.spec.hmm("sticky", **common, transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0),
]
# 3 to 5. Fit both specs and compute post-seeding regime agreement (up to state permutation).
out = returns.rheon.fit_predict(specs).collect().filter(pl.col("t") >= 500)
for name in ("default", "sticky"):
    agree = (out[name].struct.field("state") == out["regime"]).mean()
    print(f"{name}: {max(agree, 1 - agree):.0%} of the rows in their true regime")   # invariant to 0/1 swap
```

```text
default: 58% of the rows in their true regime
sticky: 93% of the rows in their true regime
```

## Read each row's regime again with later rows

**Online `state` uses strictly prior rows.** Pass `smooth_lag` to emit fixed-lag smoothed probabilities incorporating subsequent observations. On each row, the smoother writes `smoothed_state<j>` for the observation `smooth_lag` learned rows back alongside that observation's clock in `smoothed_for`. Smoothing never feeds back into the online filter, so `state` and learned parameters remain identical with or without `smooth_lag`.

1. **Configure a `clock` and `gap_cap`** so `smoothed_for` identifies each smoothed row by clock value.
2. **Set `smooth_lag` to the lookback lag in learned rows** (for example `50`). Larger lags incorporate more future evidence and use `8·k·(2·lag + 2) + 16·lag` bytes per group for `k` features within `max_state_bytes`.
3. **Join smoothed probabilities back onto the stream by matching `smoothed_for` to the clock.**

On an irregular clock, `smooth_span=D` in place of `smooth_lag` smooths each row with every row learned before the clock was `D` past it. The value is written on the first row of weight above 0 at least `D` later, read before that row, so `smoothed_state<j>` and `smoothed_for` are lists on every row, one element per row whose span closes there. The ring takes `16·k + 40` bytes a learned row and is held to `max_state_bytes` as it fills: a warning past half the cap, the call refused past it.

This example attaches a 50-row fixed-lag smoother to the sticky filter and compares filtered versus smoothed accuracy:

```python
# 1 and 2. Add a clock and a 50-row fixed-lag smoother to the sticky HMM.
smoothed = rp.spec.hmm("smoothed", clock="t", gap_cap=1.0, smooth_lag=50, **common,
                       transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0)
rows = returns.rheon.fit_predict([smoothed]).collect().select("t", "regime", pl.col("smoothed").struct.unnest())

# 3. Join smoothed_state1 back onto each row's clock via smoothed_for and compare accuracy.
later = rows.select(t="smoothed_for", later_state=(pl.col("smoothed_state1") > 0.5).cast(pl.Int64)).drop_nulls()
scored = rows.join(later, on="t").filter(pl.col("t") >= 500)
for name, column in (("filter", "state"), ("smoother", "later_state")):
    agree = (scored[column] == scored["regime"]).mean()
    print(f"{name:>8}: {max(agree, 1 - agree):.0%} of the rows in their true regime")
```

```text
  filter: 93% of the rows in their true regime
smoother: 96% of the rows in their true regime
```

Fixed-lag smoothing lifts regime accuracy from `93%` to `96%` by retroactively resolving the first few rows right after each regime switch once post-switch data confirms the change.

## Keep an extreme row from capturing a state

An extreme spike—such as a corrupted tick—can pull one hidden state's mean far away from normal data. Once stranded there, that state never wins another normal row, collapsing a two-state model down to one active state.

1. **Select one of three guards against outlier capture:**

   | guard | when to use | trade-off |
   |---|---|---|
   | clip features with Polars' `clip()` before the bank | General default for unknown regimes | Set bounds comfortably outside clean data |
   | supply fixed `means` and `covs` with `params="t"` so only transitions learn | Regimes are known ahead of time | Emission means and covariances cannot adapt to drift |
   | supply `means` and `covs` with `params="tm"` and a large `means_weight` | Regimes are roughly known and may drift slowly | `means_weight` (must be positive) acts as pseudo-rows anchoring each mean—e.g. `1,000` anchors as strongly as 1,000 prior rows |

   Increasing `prior_rows` does not prevent capture because `prior_rows` regularizes covariances while leaving state means unprotected (on the synthetic stream here, `prior_rows` of `2`, `20`, and `200` all fail identically on raw rows). Setting `learn=False` alone is insufficient without `transition`: frozen uniform transitions cause `predicted_state<j>` to tie on every row.
2. **Pass the spec to `rheon.fit_predict([hidden])`.**
3. **Run the query with `collect()`.**
4. **Check state occupancy counts** over rows following the spike.

This example simulates two overlapping 2D clusters with a sticky chain (`0.5%` switch rate per row) and plants one extreme outlier at `(1000, 1000)` on row 2,000. It compares raw inputs, clipped inputs (`±5`), held emissions (`params="t"`), and anchored means (`params="tm"`, `means_weight=1_000.0`):

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate a sticky two-state chain over overlapping clusters and inject one extreme spike at row 2,000.
rng = np.random.default_rng(12)
n = 6_000
state = np.zeros(n, dtype=int)
for i in range(1, n):                                         # 0.5% probability of switching regimes per row
    state[i] = 1 - state[i - 1] if rng.random() < 0.005 else state[i - 1]
xy = np.array([[-0.75, -0.75], [0.75, 0.75]])[state] + rng.standard_normal((n, 2))
xy[2_000] = [1_000.0, 1_000.0]                                # isolated extreme outlier
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "truth": state}).write_parquet("states.parquet")

# 1. Fit the same online HMM on raw features vs. features clipped to [-5, 5].
hidden = rp.spec.hmm("hidden", features=["x", "y"], n_components=2, precision_prior=1e-2,
                     warm_rows=500, half_life=float("inf"))
raw = pl.scan_parquet("states.parquet")
clipped = raw.with_columns(pl.col("x", "y").clip(-5.0, 5.0))
# 2 to 4. Evaluate accuracy and per-state row counts across the final 3,000 rows.
for name, query in (("raw", raw), ("clipped", clipped)):
    rows = query.rheon.fit_predict([hidden]).collect().unnest("hidden").tail(3_000)
    agree = (rows["state"] == rows["truth"]).mean()
    held = [(rows["state"] == s).sum() for s in (0, 1)]
    print(f"{name}: {max(agree, 1 - agree):.0%} in their true state; state 0 holds {held[0]} rows, state 1 {held[1]}")

# Test known emissions on raw rows: transitions only (params="t") vs. anchored means (means_weight=1,000).
given = dict(features=["x", "y"], n_components=2, precision_prior=1e-2, half_life=float("inf"),
             means=[-0.75, -0.75, 0.75, 0.75], covs=[1.0, 0.0, 0.0, 1.0] * 2)
for name, spec in (("held", rp.spec.hmm("hidden", params="t", **given)),
                   ("anchored", rp.spec.hmm("hidden", params="tm", means_weight=1_000.0, **given))):
    rows = raw.rheon.fit_predict([spec]).collect().unnest("hidden").tail(3_000)
    agree = (rows["state"] == rows["truth"]).mean()
    held = [(rows["state"] == s).sum() for s in (0, 1)]
    print(f"{name}: {max(agree, 1 - agree):.0%} in their true state; state 0 holds {held[0]} rows, state 1 {held[1]}")
```

```text
raw: 53% in their true state; state 0 holds 3000 rows, state 1 0
clipped: 93% in their true state; state 0 holds 1383 rows, state 1 1617
held: 97% in their true state; state 0 holds 1561 rows, state 1 1439
anchored: 95% in their true state; state 0 holds 1674 rows, state 1 1326
```

On the raw stream, state 1 absorbs the `(1000, 1000)` outlier and holds `0` of the final `3,000` rows, collapsing accuracy to `53%`. Clipping (`93%`), held emissions (`97%`), and anchored means (`95%`) all keep both states active and balanced.

## Key parameters

Control state persistence, retrospective smoothing, outlier anchoring, and seeding with these core `hmm` parameters:

| parameter | default | effect |
|---|---|---|
| `n_components` | required | Number of hidden regimes (`2` to `1,024`). |
| `precision_prior` | required | Positive ridge on each state covariance in squared feature units. |
| `transition` / `transition_prior` | uniform / `1.0` per cell | Prior transition matrix and pseudo-count per cell keeping regimes sticky across noisy rows. |
| `smooth_lag` | `None` | Fixed-lag smoother lookback in learned rows, writing `smoothed_state<j>` and `smoothed_for` without altering online filtering. |
| `params` / `means_weight` | `"tmc"` / `1.0` | Subset of `"tmc"` (`t` transitions, `m` means, `c` covariances) that learns, plus pseudo-row anchor weight on given `means`. |
| `warm_rows` | `max(1_000, n_components)` | Learned rows buffered to seed states before filtering begins when `means` and `covs` are omitted. |
| `init_metric` | `"raw"` | Units the seeding measures distances in: the features' own, or under `"spread"` each one's spread, for features in different units. |

## Check that it worked

Inspect recent state counts alongside regime agreement on a labeled or simulated stretch. Every active regime should retain balanced occupancy without collapsing onto a single state.

| what you see | what it means | what to do |
|---|---|---|
| low regime accuracy when regimes differ mainly in volatility | single rows carry weak evidence and the default prior lacks persistence | add a sticky `transition` matrix and `transition_prior` |
| one state holds zero rows over a long stretch | an extreme spike captured that state's mean | clip features in Polars before the bank, or fix emissions with `params="t"` |
| every row predicts `state` `0` under `learn=False` | frozen transitions default to uniform, causing tied state probabilities | pass a sticky `transition`, or learn transitions via `params="t"` |
| every field null except `weight_sum`, `settled_frac`, `withheld_reason`, and `coef` | fewer than `warm_rows` rows have arrived to seed the states | evaluate rows after seeding, or supply explicit `means` and `covs` |
| states split by direction instead of volatility under default prior | k-means seeding separates means rather than variances | pass a sticky `transition` and `transition_prior` first; supply explicit `means` and `covs` if needed |

When regimes do not recur from a fixed state list and you want online changepoint probabilities instead, switch to `bocpd` in [Choose a changepoint hazard](choose-a-changepoint-hazard.md). For clustering rows without Markov transition persistence, use `gmm` in [Cluster rows with a Gaussian mixture](cluster-with-a-gaussian-mixture.md).

## Next steps

Extend this workflow with related guides and references:

- [`hmm` in MODELS.md](../models/regimes.md#hmm--which-regime-are-we-in) — filtering equations, transition priors, and smoothing details.
- [`hmm` in OUTPUTS.md](../OUTPUTS.md#hmm) — exact state, probability, and fixed-lag smoother output fields.
- [Choose a changepoint hazard](choose-a-changepoint-hazard.md) — detect open-ended regime breaks online with `bocpd`.
- [Seeding: a model that places its starting values](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values) — how startup buffers initialize state means and covariances.
