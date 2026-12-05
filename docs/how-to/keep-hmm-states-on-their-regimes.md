<!-- kind: how-to -->
# Keep `hmm` states on their regimes

This how-to is for anyone who fits `hmm` to name the regime a stream is
in, and wants each hidden state to stay one regime of the data. It tells
the filter (the model's row-by-row estimate of which state the stream
is in) that regimes last, with a sticky transition prior, and keeps a
single extreme row from capturing a state. It also reads each row's
regime again once later rows are in, with `smooth_lag`.

## Prerequisites

These steps need the library, a stream and a spec:

- rheon installed with Polars, and numpy to make the second example's data.
- A stream of numeric
  [feature](../GLOSSARY.md#the-model-bank-and-what-it-reads) columns,
  saved as a file in clock order, to read back with `pl.scan_parquet`.
- An [`hmm`](../MODELS.md#hmm--which-regime-are-we-in) spec: the number
  of regimes in `n_components`, and a small `precision_prior`, a ridge on
  each state's covariance in the features' squared units. Under the default
  `covariance_type = "full"`, and under `"diag"` and `"spherical"` (one
  variance a state), a model that learns reads the ridge only where every
  feature's pooled variance is 0: each state's covariance forgets toward a
  prior worth `prior_rows` rows instead. `covariance_prior` and
  `covariance_weight` give hmmlearn's conjugate prior in its place.
- A rough length for a regime, in rows.

## Tell the filter that regimes last

Use a sticky prior when one row says little about its regime, such as
returns whose spread changes. The filter carries what the rows before have
shown into each row's answer through a transition matrix, the chance of
each state given the last. A prior that makes staying likely lets it weigh
each row against those before it.

1. **Give `transition=` a matrix whose diagonal is near 1,** flattened row
   by row. For regimes of about 500 rows, a chance of 0.002 a row to leave
   gives `[0.998, 0.002, 0.002, 0.998]`.
2. **Give `transition_prior=` the prior's weight,** such as `500.0`. It
   is a pseudo-count per cell: with `transition` given, each row of the
   prior counts as `transition_prior × n_components` transitions, so
   `500.0` at two states counts as 1,000. The matrix learned from the rows
   starts at the given one and moves from it as the counts grow.
3. **Add the specs to the query with `rheon.fit_predict(specs)`.**
4. **Run the query with `collect()`.**
5. **Read each row's `state`.** The states are numbered as they were
   seeded, so match them to your regimes on rows you know.

This code makes the stream of [Detect changes and
regimes](choose-a-model.md#detect-changes-and-regimes): two series whose
returns take turns, 500 rows at a time, between a calm regime and one 2.7
times as wide, made with `rp.sim.regimes`. It fits the filter under the
default prior and under a sticky one, and scores the rows after seeding:

```python
import polars as pl
from rheon import polars as rp

# Two series whose returns take turns, 500 rows a regime, and the regime each row was drawn in.
sim = rp.sim.regimes(
    2, states=[0.3, 0.3], transition=[[0.0, 1.0], [1.0, 0.0]],
    n_blocks=6, rows_per_block=500,
    scale_state=[0.0, 1.0],                                   # regime 1's returns are e = 2.7 times as wide
    seed=3,
)
truth = sim["truth_rows"].select("t", regime="state")
sim["rows"].join(truth, on="t").write_parquet("regimes.parquet")
returns = pl.scan_parquet("regimes.parquet").with_columns(pl.col("x_1", "x_2").diff())   # from the levels

# 1 and 2. The same filter under the default prior and under a sticky one.
common = dict(features=["x_1", "x_2"], n_components=2, half_life=float("inf"), precision_prior=1e-2, warm_rows=500)
specs = [
    rp.spec.hmm("default", **common),
    rp.spec.hmm("sticky", **common, transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0),
]
# 3 to 5. Add both specs, run, and read the share of the rows after seeding each puts in its true regime.
out = returns.rheon.fit_predict(specs).collect().filter(pl.col("t") >= 500)
for name in ("default", "sticky"):
    agree = (out[name].struct.field("state") == out["regime"]).mean()
    print(f"{name}: {max(agree, 1 - agree):.0%} of the rows in their true regime")   # read either numbering
```

```text
default: 58% of the rows in their true regime
sticky: 93% of the rows in their true regime
```

## Read each row's regime again with later rows

**A row's `state` is read before the row, from the rows up to it. To read
each row's regime with the rows after it as well, give `smooth_lag`.**
The fixed-lag smoother writes, on each row, `smoothed_state<j>` for the
row `smooth_lag` learned rows earlier, and that row's clock in
`smoothed_for`. It never feeds back into the filter, so `state` and the
fit are the same with or without it.

1. **Give the spec a `clock`, with its `gap_cap`,** so that
   `smoothed_for` names each smoothed row by its clock.
2. **Give `smooth_lag` the learned rows to wait,** such as 50. A longer
   lag reads more later rows, and holds `8·k·(2·lag + 2) + 16·lag` bytes
   a group for `k` features, within `max_state_bytes`.
3. **Join the smoothed probabilities back to their rows on the clock,**
   from `smoothed_for`.

This code smooths the sticky filter of the first recipe, and scores the
filter and the smoother on the same rows:

```python
# 1 and 2. The sticky filter, with a clock and a smoother 50 learned rows behind.
smoothed = rp.spec.hmm("smoothed", clock="t", gap_cap=1.0, smooth_lag=50, **common,
                       transition=[0.998, 0.002, 0.002, 0.998], transition_prior=500.0)
rows = returns.rheon.fit_predict([smoothed]).collect().select("t", "regime", pl.col("smoothed").struct.unnest())

# 3. Each row's state from the smoother 50 rows later, joined back on the clock.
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

The smoother puts more rows in their true regime. After a switch the
filter needs a few rows to see that the regime has changed, and the
smoother has seen them.

## Keep an extreme row from capturing a state

Use these steps when the stream can hold a row far outside the rest, such
as a bad tick. Such a row can be captured by one state, moving that
state's mean far from the data. A state that then stops winning rows keeps
that mean, so the model is left one state short.

1. **Choose a guard:**

   | guard | when | what to watch |
   |---|---|---|
   | clip the features with Polars' `clip()` in the query before the bank | in general | set the bounds where the clean rows do not reach |
   | give the states with `means` and `covs`, and let only the transitions learn with `params="t"` | you know the regimes in advance | the states no longer follow the stream |
   | give `means` and `covs`, let the means learn with `params="tm"`, and anchor them with a large `means_weight` | you know the regimes roughly | `means_weight` counts rows: at 1,000 a mean moves as if it had already seen 1,000 rows at the given mean |

   A larger `prior_rows` is no guard: it pulls covariances, and the row
   drags the mean of the state that takes it. On the stream below the raw
   rows left the same share in their true state at `prior_rows` of 2, 20
   and 200. Nor is `learn=False` alone: it freezes the transitions too, at
   uniform unless you give `transition`, and `state` reads the largest
   `predicted_state<j>`, which then ties on every row.

2. **Add the spec to the query with `rheon.fit_predict([hidden])`.**
3. **Run the query with `collect()`.**
4. **Count the rows each state holds** over a stretch after the extreme
   row.

This code makes two overlapping blobs and a sticky chain that switches
between them about once in 200 rows. It plants one row at (1000, 1000),
and fits the filter on the raw rows and on rows clipped to ±5. Then it
fits the raw rows from the planted states, with the states held and with
the means anchored:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# A sticky two-state chain, two overlapping blobs it switches between, and one extreme row.
rng = np.random.default_rng(12)
n = 6_000
state = np.zeros(n, dtype=int)
for i in range(1, n):                                         # each row has a 0.5% chance of a switch
    state[i] = 1 - state[i - 1] if rng.random() < 0.005 else state[i - 1]
xy = np.array([[-0.75, -0.75], [0.75, 0.75]])[state] + rng.standard_normal((n, 2))
xy[2_000] = [1_000.0, 1_000.0]                                # the extreme row
pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "truth": state}).write_parquet("states.parquet")

# 1. The same filter on the raw rows and on rows clipped before the bank.
hidden = rp.spec.hmm("hidden", features=["x", "y"], n_components=2, precision_prior=1e-2,
                     warm_rows=500, half_life=float("inf"))
raw = pl.scan_parquet("states.parquet")
clipped = raw.with_columns(pl.col("x", "y").clip(-5.0, 5.0))
# 2 to 4. Add the spec, run, and read the last 3,000 rows: the share in their true state, and the rows each state holds.
for name, query in (("raw", raw), ("clipped", clipped)):
    rows = query.rheon.fit_predict([hidden]).collect().unnest("hidden").tail(3_000)
    agree = (rows["state"] == rows["truth"]).mean()
    held = [(rows["state"] == s).sum() for s in (0, 1)]
    print(f"{name}: {max(agree, 1 - agree):.0%} in their true state; state 0 holds {held[0]} rows, state 1 {held[1]}")

# The planted states given, flattened: only the transitions learn, or the means learn too at 1,000 rows' weight.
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

On the raw rows one state took the extreme row and never won another, so
every later row went to the other state. Clipped, both states keep their
blobs, and so do the given states, held or anchored, on the raw rows.

## Check that it worked

Count the rows each state holds over a recent stretch, and, on rows whose
regime you know, the share in their true state, as the recipes do.

| what you see | what it means | what to do |
|---|---|---|
| few rows in their true regime, where a regime shows only over many rows, such as a spread that widens | one row says little about its regime, and the default prior does not say that regimes last | give a sticky `transition` and a `transition_prior` |
| one state holds no rows over a long stretch | an extreme row captured it | clip the features before the bank, or give the states with `params="t"` |
| every row reads `state` 0 under `learn=False` | the frozen transitions are uniform, so the predicted probabilities tie | give a sticky `transition`, or learn the transitions with `params="t"` |
| every field but `weight_sum`, `settled_frac`, `withheld_reason` and `coef` null | the group has not yet had `warm_rows` rows to seed its states from | read the rows after seeding, or give the states with `means` and `covs` |
| the states split the rows by direction, and never by regime, under the default prior | the regimes differ in their covariance alone, which the default seeding by k-means cannot see | give a sticky `transition` and a `transition_prior` first, as the first recipe does; give `means` and `covs` where that does not suffice |

The fields are defined in [OUTPUTS.md](../OUTPUTS.md#hmm), and every
parameter in `hmm`'s
[docstring](https://rheon-dev.github.io/rheon/spec.html#rheon.spec.hmm),
whose Notes, under *Limits* and *The transition prior*, give the rules.
[Seeding: a model that places its starting
values](../explanation/warm-up-and-readiness.md#seeding-a-model-that-places-its-starting-values)
says how the states are seeded.
