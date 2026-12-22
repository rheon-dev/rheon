<!-- kind: how-to -->
# Fit a hazard model to time-to-event data

Estimate how features move the rate of an event up or down, such as a failure, a churn or a missed payment. The stream follows subjects over time, and some leave before the event happens. Two standard hazard models are generalized linear models on rows of one subject over one stretch of time, so `glm` fits them in one pass. The piecewise-exponential model is a Poisson count with the time at risk as its `exposure`. The discrete-time proportional-hazards model is a binomial event under the complementary log-log link, `link="cloglog"`. Each coefficient is a log hazard ratio, as a Cox model's is.

## Prerequisites

Before you start, make sure you have:

- rheon installed with Polars, plus NumPy for the recipe (which generates its own Parquet input).
- One row per subject with its entry time, the time it was last seen, whether the event happened then, and its features.
- Familiarity with [Fit a generalized linear model](fit-a-generalized-linear-model.md), whose `offset` and `exposure` parameters this guide uses.

## Split each subject into pieces at risk

**The piecewise-exponential model holds the hazard constant within fixed intervals of follow-up** (Holford 1980; Laird and Olivier 1981). A subject at risk for `u` time units of an interval at hazard `h` has the likelihood of a Poisson count of `0` or `1` events with mean `u·h`. So the model is a Poisson `glm` on one row per subject per interval. The target is the event indicator, and the time at risk is the `exposure`. The features are an indicator per interval past the first, then the subject's own features. A subject's rows are not independent observations, but their likelihoods multiply to the subject's own. That is what makes the fit exact rather than an approximation.

**A piece is learned when it is known whether it ended in the event**: at the subject's entry time plus the piece's end. Sorting the pieces by that time gives the stream a live system sees. Each prediction then comes before its own piece is learned.

1. **Split each subject at the interval cuts**, one row a piece, with its time at risk as `exposure` and `died` as `1` on the piece that ends in the event.
2. **Sort the pieces by the time each is known**, the subject's entry plus the piece's end.
3. **Fit a Poisson `glm`** on the interval indicators and the subject's features, with `exposure="exposure"`.
4. **Read `bank.coef()`**: each coefficient is a log hazard ratio.

This recipe simulates `20,000` subjects entering over `500` time units. The baseline hazard is `0.10`, `0.05` and `0.08` on the intervals `[0, 2)`, `[2, 5)` and `[5, 10)`, and the log hazard ratios are `0.5` for `x` and `-0.7` for `z`. Each subject is censored at a whole number of time units drawn uniformly from `2` to `14` and capped at `10`, as a study that reviews its subjects once a period would be:

```python
import numpy as np
import polars as pl
from rheon import polars as rp

# Simulate the subjects: a piecewise-constant baseline hazard, two features, random censoring.
rng = np.random.default_rng(4)
n = 20_000
cuts = np.array([0.0, 2.0, 5.0, 10.0])
base = np.array([0.10, 0.05, 0.08])
x = rng.standard_normal(n)
z = (rng.random(n) < 0.4).astype(float)
risk = np.exp(0.5 * x - 0.7 * z)
# Draw each event time by inverting the cumulative hazard, then censor it.
need = rng.exponential(size=n) / risk
cum = np.concatenate([[0.0], np.cumsum(base * np.diff(cuts))])
k = np.minimum(np.searchsorted(cum, need, side="right") - 1, 2)
time = np.where(need < cum[-1], cuts[k] + (need - cum[k]) / base[k], np.inf)
censor = np.minimum(np.floor(rng.uniform(2.0, 15.0, n)), 10.0)
stop = np.minimum(time, censor)
entry = rng.uniform(0.0, 500.0, n)
pl.DataFrame(
    {"entry": entry, "stop": stop, "event": time <= censor, "x": x, "z": z}
).write_parquet("subjects.parquet")

# Split each subject at the cuts: a row a piece at risk, its exposure and whether it ended in the event.
intervals = pl.LazyFrame({"k": [0, 1, 2], "lo": cuts[:-1], "hi": cuts[1:]})
pieces = (
    pl.scan_parquet("subjects.parquet")
    .join(intervals, how="cross")
    .filter(pl.col("stop") > pl.col("lo"))
    .with_columns(
        exposure=pl.min_horizontal("stop", "hi") - pl.col("lo"),
        died=(pl.col("event") & (pl.col("stop") <= pl.col("hi"))).cast(pl.Float64),
        known=pl.col("entry") + pl.min_horizontal("stop", "hi"),
        piece_2=(pl.col("k") == 1).cast(pl.Float64),
        piece_3=(pl.col("k") == 2).cast(pl.Float64),
    )
    .sort("known")
)
pieces.sink_parquet("pieces.parquet")

# Fit the Poisson model with the time at risk as its exposure.
hazard = rp.spec.glm(
    "hazard",
    targets=["died"],
    features=["piece_2", "piece_3", "x", "z"],
    family="poisson",
    exposure="exposure",
    half_life=float("inf"),
)
bank = rp.ModelBank([hazard])
out = bank.fit_predict(pl.read_parquet("pieces.parquet"))
print(f"pieces: {out.height:,}, events: {int(out['died'].sum()):,}")
print("planted: intercept -2.30, piece_2 -0.69, piece_3 -0.22, x 0.5, z -0.7")
print(bank.coef().select("term", pl.col("coef").round(2)))
```

```text
pieces: 45,799, events: 7,000
planted: intercept -2.30, piece_2 -0.69, piece_3 -0.22, x 0.5, z -0.7
shape: (5, 2)
┌───────────┬───────┐
│ term      ┆ coef  │
│ ---       ┆ ---   │
│ str       ┆ f64   │
╞═══════════╪═══════╡
│ intercept ┆ -2.33 │
│ piece_2   ┆ -0.64 │
│ piece_3   ┆ -0.21 │
│ x         ┆ 0.51  │
│ z         ┆ -0.71 │
└───────────┴───────┘
```

The intercept is the log baseline hazard of the first interval. Each `piece_*` coefficient is the log ratio of its interval's baseline to the first's: `ln 0.5 = -0.69` and `ln 0.8 = -0.22`. Each feature's coefficient is its log hazard ratio, so a unit of `x` multiplies the hazard by `e^0.51 = 1.67`. Every coefficient is within two standard errors of its planted value. Statsmodels' `GLM` with `exposure=` on the same rows agrees to two decimals. `pred_died` is the expected number of events in the piece, `exposure · e^η`, read before the piece is learned.

## Fit a discrete-time hazard when only the period is known

**When an event is recorded only by the period it falls in**, such as a year or a billing cycle, fit the chance of the event in each period a subject enters alive. If the hazard is proportional within the period, that chance is `1 − exp(−e^η)`, with `η` the log of the period's integrated hazard. That is the binomial family under the complementary log-log link. Its coefficients are the same log hazard ratios as the continuous model's (Prentice and Gloeckler 1978). The logit link fits a different model, a proportional-odds one. Its coefficients come near the log hazard ratios only when events are rare in every period.

This block reads the same subjects by whole years. Each is censored at a whole year, so it is at risk for the whole of every year it starts alive:

```python
# One row a subject a year it starts alive: whether the event fell in that year.
years = pl.LazyFrame({"year": np.arange(10, dtype=np.float64)})
periods = (
    pl.scan_parquet("subjects.parquet")
    .join(years, how="cross")
    .filter(pl.col("stop") > pl.col("year"))
    .with_columns(
        died=(pl.col("event") & (pl.col("stop") < pl.col("year") + 1)).cast(pl.Float64),
        known=pl.col("entry") + pl.col("year") + 1,
        piece_2=pl.col("year").is_between(2, 4).cast(pl.Float64),
        piece_3=(pl.col("year") >= 5).cast(pl.Float64),
    )
    .sort("known")
)
periods.sink_parquet("periods.parquet")

# Fit the binomial model under the complementary log-log link.
discrete = rp.spec.glm(
    "discrete",
    targets=["died"],
    features=["piece_2", "piece_3", "x", "z"],
    family="binomial",
    link="cloglog",
    half_life=float("inf"),
)
bank = rp.ModelBank([discrete])
bank.fit(pl.read_parquet("periods.parquet"))
print(bank.coef().select("term", pl.col("coef").round(2)))
```

```text
shape: (5, 2)
┌───────────┬───────┐
│ term      ┆ coef  │
│ ---       ┆ ---   │
│ str       ┆ f64   │
╞═══════════╪═══════╡
│ intercept ┆ -2.33 │
│ piece_2   ┆ -0.64 │
│ piece_3   ┆ -0.21 │
│ x         ┆ 0.51  │
│ z         ┆ -0.71 │
└───────────┴───────┘
```

Every coefficient is the continuous model's to two decimals. Statsmodels' `GLM` with `Binomial(links.CLogLog())` on the same rows agrees to three. The intercept and the `piece_*` coefficients are the log of each year's integrated baseline hazard. With a hazard constant over whole years, that is the log hazard itself. The same rows under the logit give `0.54` for `x` and `-0.74` for `z`: odds ratios in place of hazard ratios. A period shorter than the rest, such as a subject's last and partial year, takes its length `u` as `exposure`. That gives `1 − exp(−u·e^η)`, the chance of the event in `u` time units at that hazard.

## Key parameters

| parameter | value | why |
|---|---|---|
| `family`, `link` | `"poisson"` with the default `"log"`; or `"binomial"` with `"cloglog"` | the likelihood of an event count at a constant hazard, or of an event in a period under proportional hazards |
| `exposure` | the time at risk in the row | adds `ln u` to `η` with its coefficient held at `1`, so the coefficients are on the hazard's scale, not on the count's |
| `features` | an indicator per interval past the first, then the subject's features | the intervals carry the baseline hazard's shape, the features their log hazard ratios |
| `half_life` | `float("inf")`, or the time over which a hazard ratio may drift | a finite half-life weighs recent pieces more, so the fit follows a change while new subjects keep entering. On a closed cohort, or once entries slow or stop, surviving pieces arrive later than events of the same cohort and dominate the tail, pulling the baseline hazards down. Keep `float("inf")` on a closed cohort, and drop pieces past the last entry time (`known <= max(entry)`) when judging a finite `half_life` |

## Check the result

**Compare the expected events with the events, in each interval.** `pred_died` sums to the expected count of events, each read before its piece is learned. Once the fit has had its first rows, each interval's sum should be close to its count:

```python
# Sum the expected and the observed events over the later half of the pieces.
late = out.slice(out.height // 2).with_columns(
    interval=(1 + pl.col("piece_2") + 2 * pl.col("piece_3")).cast(pl.Int64),
    pred=pl.col("hazard").struct.field("pred_died"),
)
check = late.group_by("interval").agg(
    expected=pl.col("pred").sum().round(0), observed=pl.col("died").sum()
)
print(check.sort("interval"))
```

```text
shape: (3, 3)
┌──────────┬──────────┬──────────┐
│ interval ┆ expected ┆ observed │
│ ---      ┆ ---      ┆ ---      │
│ i64      ┆ f64      ┆ f64      │
╞══════════╪══════════╪══════════╡
│ 1        ┆ 1563.0   ┆ 1582.0   │
│ 2        ┆ 864.0    ┆ 850.0    │
│ 3        ┆ 1100.0   ┆ 1058.0   │
└──────────┴──────────┴──────────┘
```

| what you see | what it means | what to do |
|---|---|---|
| a `ReadinessWarning` that the refit filled the room `max_state_bytes` gives it, and `refit_at_room` of `1` in `bank.summary()` | the pieces known first are the short ones, mostly events, so the mix of rows moves until one follow-up horizon has passed, and the one-pass fit lags the move. The refit of the first rows waits until the one-pass fit run from its last try is within a quarter of a standard error of the batch fit of the same rows; with entries over `50` time units in place of `500` the room fills first, and the refit keeps it, freezing its oldest pieces at the batch fit of their time, until the two agree. `piece_3` then finished `0.34` standard errors from statsmodels' fit of the same rows (on two other seeds `0.08` and `0.24`), where a refit that ended at the room left it `3.5` off | nothing, if the fit is close enough; a larger `max_state_bytes` lets the refit hold more pieces (at `1 MB`, `0.03`), and `refit_span`, with a `clock` on the known time, sets the stretch it fits instead, one follow-up horizon or more |
| the features' coefficients under `"logit"` larger in size than under `"cloglog"` | the logit fits odds ratios, which exceed hazard ratios where events are common | use `link="cloglog"` for hazard ratios |
| baseline hazards (`intercept`, `piece_*`) too low under a finite `half_life` | a piece that survives an interval is known at the interval's end, later than a piece that ends in an event. When entries slow or stop (for example, `known > max(entry)` in a fixed-window study), survivors make up a larger share of the latest pieces, and exponential decay weighs them more than earlier events of the same cohort, especially on longer intervals | keep `half_life=float("inf")` on a closed cohort; on a cohort whose intake stops, filter to `known <= max(entry)` when evaluating a finite `half_life`, or choose a `half_life` much larger than the follow-up horizon |
| an error naming an exposure of `0` and its row | a piece of no time at risk, such as a subject that left at the instant a piece began | drop pieces whose exposure is `0` before the bank |

## Next steps

Read on for the model's settings and its gates:

- [Fit a generalized linear model](fit-a-generalized-linear-model.md) — the families, the links, `offset` and `exposure`.
- [Decide when a model is ready](decide-when-a-model-is-ready.md) — the gates that hold `pred_died` back while the fit is unidentified.
- [`glm` reference](../models/regression.md#glm--generalized-linear-models-poisson-gamma-binomial-tweedie) — the Newton step and the links' equations.
