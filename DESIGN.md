# The level's weight in `holt`'s known and heuristic starts

Not for merging. `review/level_start.py` makes the numbers (numpy, 13 s, 400 series a line).

## What is wrong

A known start is a state: a level and a trend, one clock unit before the first row (a season's bucket under a season). The level's gain is a
weighted mean's, `g = w / W'`, `W' = lam*W + w`, and `W` must stand for the evidence behind the given level. The trend's `V` is a span of clock,
about `half_life / ln 2` whatever the rows do. `W` is a weight of rows: a rate of rows, `rho` a clock unit, times that same span. The start gives
the span and not the rate. 2.2.0 reads the rate off the first step, one row of weight 1 in one clock unit, and keeps it: hourly rows on a clock in
seconds begin with 3,600 times their evidence, and rows of weight 1,000 with a thousandth of it. Both are forgotten only at the half-life, 12 and 10
half-lives for those factors.

## What a start claims

That the rows behind it were like the rows to come: the gains a state of this kind has settled to, statsmodels' reading of one. So the rate is the
stream's own, and it is learned as the rows come. Let `T` be the clock since the start stood and `A = sum(lam^age * w)` the decayed weight of the rows
learned since. Of the span a settled weight covers, the rows have filled `u = 1 - lam^T`, and the start's share is the rest, `lam^T`. At one rate over
both,

    W = A + (lam^T / (1 - lam^T)) * A = A / u,        g = w * u' / A',        u' = (1 - lam) + lam*u,        A' = lam*A + w

No count of rows is in it. As `u` goes to 1 the start is forgotten and `W` is `A`, the warm start's own weighted mean.

- Even steps equal to the first, one weight: `A = w(1 - lam^(ns))/(1 - lam^s)` and `u = 1 - lam^(ns)`, so `W = w/(1 - lam^s)`, settled, from the first
  row, and `g = 1 - lam^s`: statsmodels' gain. The branch that keeps its bits at weight 1 stays.
- Even steps of another size: the first step's one clock unit is wrong for one row and `W` is off by `n/(n - 1)` at row `n`.
- The first row: `g = 1 - lam^(first step)` at any weight. Every weight times a constant moves no forecast.
- Rows at one stamp: `u` stands and `A` grows, so each counts.

## State

None new. `A` is `w_level`, which a fixed form keeps already. `u` goes where a fixed form keeps the trend's count by rows, `w_trend`, which nothing
reads. `gain_w[0]` stays `W`. A state of schema 75 or earlier has `W` and `A`, so `u = A / W` on loading: the gain goes on from the very `W` it was saved
with, to the bit on an even clock of the first step's size, and one that began 3,600 times too heavy is corrected as the next rows come. No row's weight
and no step is read at the load, and nothing is marked.

## Simulation

A start drawn from the filter's settled covariance, the local linear trend the half-lives describe; the forecast's rms error over the exact filter's, by
rows 1-10 / 11-50 / 51-200 / 201-1200. "One step": settled at the first step between two learned rows, the review's suggestion for even clocks.

| clock, first step in mean steps, weights, half-life | 2.2.0 | one step | `A / u` |
|---|---|---|---|
| even, 1, unit, 20 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| even, 1/3600, unit, 20 | 1.11 / 1.53 / 3.10 / 1.25 | 1.02 / 1.01 / 1.00 / 1.00 | 1.03 / 1.01 / 1.00 / 1.00 |
| even, 1/3600, unit, 50 | 1.04 / 1.22 / 1.96 / 2.41 | 1.01 / 1.00 / 1.00 / 1.00 | 1.01 / 1.01 / 1.00 / 1.00 |
| even, 60, unit, 20 | 1.65 / 1.10 / 1.01 / 1.00 | 2.48 / 2.09 / 1.05 / 1.00 | 1.65 / 1.09 / 1.00 / 1.00 |
| Poisson, 1, unit, 50 | 1.00 / 1.00 / 1.00 / 1.00 | 1.04 / 1.09 / 1.12 / 1.01 | 1.01 / 1.01 / 1.00 / 1.00 |
| Poisson, 1/3600, unit, 50 | 1.03 / 1.22 / 1.96 / 2.55 | 1.03 / 1.06 / 1.11 / 1.01 | 1.00 / 1.00 / 1.00 / 1.00 |
| bursty, 1, unit, 20 | 1.00 / 1.00 / 1.00 / 1.00 | 1.07 / 1.26 / 1.70 / 1.08 | 1.03 / 1.02 / 1.00 / 1.00 |
| five a stamp, 1/3600, unit, 50 | 1.02 / 1.19 / 1.89 / 2.48 | 1.02 / 1.19 / 1.89 / 2.48 | 1.02 / 1.02 / 1.01 / 1.00 |
| even, 1, lognormal, 20 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.08 / 1.03 / 1.00 / 1.00 |
| even, 1, all 1,000, 50 | 4.74 / 1.80 / 1.08 / 1.00 | 5.31 / 1.83 / 1.08 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| Poisson, 1, all 1,000, 50 | 4.66 / 1.83 / 1.10 / 1.00 | 5.22 / 1.90 / 1.11 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |

What it costs: where the rows happen to come one a clock unit at weight 1 on average, 2.2.0 was given the rate and `A / u` must learn it, up to 5% of the
error in the first ten rows at one weight and 8% at lognormal ones. A first step 60 times the rows' own (rows a second apart on a clock in minutes) keeps
2.2.0's error: the start says it stood a minute before the first row, and 60 steps of drift are allowed for. Counting `u` and `A` from the first row and
not from the start was tried too: worse in most lines, 2.5 there.

## Not touched

A seasonal value's weight starts settled at one row of weight 1 a visit. Rows of another weight, or several a bucket, have the same fault there; it is
written here for a task of its own.
