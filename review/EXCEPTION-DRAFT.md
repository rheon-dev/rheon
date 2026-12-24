# Draft: rule 5's hundred-and-fifth exception, and the paragraph for the user

Written by the reviewer of `vm/fix-holt` (c6946bbe3..25056b71d), 2026-12-24. It is
written for the build **after** the review's two required changes (the trend's weight
is the decayed clock alone; a loaded weight is put on the clock from the clock the fit
has seen and the next learned step, reading no row's weight). Every number below was
measured on 25056b71d at unit weights, where that build and the required form are the
same recursion (checked in numpy, `sim/exp12.py`); the numbers in square brackets must
be measured again on the final commit before this is filed.

## For `docs/records/STATE-CONTINUATION.md`

A hundred-and-fifth, **granted by the user, [date]** (PLAN 908): `holt`'s trend
weighs a slope by the clock it was measured over. Each learned row reads a slope, the
level's move over its step, and the trend is the mean of those slopes. Through schema
75 each slope counted its row's weight whatever its step, so the trend's weight in the
state (`w_trend` under the warm start, the second number of each `gain_w` pair under a
known or heuristic start) is a decayed sum of row weights, `Σ λ^age·w`. From schema 76
it is the decayed clock those slopes were measured over, `Σ λ^age·s`, and the trend is
the level's total move over that clock: `V' = λ_b·V + s`,
`b' = (λ_b·V·b + (l' − l))/(λ_b·V + s)`. A row at the last row's stamp adds its move
and no clock. The layout is unchanged; the meaning of that one number is not.

What a state of schema 61 to 75 keeps, to the bit: the level, the trend, the level's
weight, the line fit, the season and its weights, the rows a heuristic start holds,
`weight_sum`. So the first forecast after the load is the one 2.2.0 would have served:
0 difference over 528 states saved by the 2.2.0 wheel after 2,000 rows (11 kinds of
clock and weight, 6 seeds, 8 targets).

What is converted: the trend's weight. The steps it was gathered over are not in the
state, so it is read from the clock the fit has seen (twice the line fit's mean age;
all of it where a state keeps no line fit) and the step of the target's next learned
row, `(1 − λ_b^span)·s/(1 − λ_b^s)`, which at a step of 0 is
`(1 − λ_b^span)·half-life/ln 2`. On even steps that is the weight a model of this
build has gathered, whatever the rows' weights. Until that row the old number stays in
its place below 0, and a state saved in between holds it so: a form of the field new
in schema 76, frozen by the fixture `[holt_slopes_by_rows]`.

How far the forecasts then move, against a model of this build that never stopped
(48 states a clock, level half-life 50, trend half-life 200, in noise standard
deviations; median, ninth decile, largest):

| clock | first 200 clock units | 200 to 600 | 600 to 1,000 | past 1,000 |
|---|---|---|---|---|
| even, one weight | 4e-16 / 2e-15 / 4e-15 | 1e-15 / 4e-15 / 1e-14 | the same | the same |
| uniform(0.5, 1.5) steps | 0.012 / 0.028 / 0.041 | 0.009 / 0.016 / 0.027 | 0.001 / 0.003 / 0.004 | under 0.0004 |
| lognormal steps, sigma 1 | 0.07 / 0.15 / 0.31 | 0.04 / 0.09 / 0.16 | 0.007 / 0.015 / 0.026 | under 0.003 |
| whole stamps, about 3 rows each | 0.014 / 0.033 / 0.049 | 0.009 / 0.022 / 0.036 | 0.001 / 0.003 / 0.006 | under 0.0005 |
| Poisson arrivals at 1 ms | 0.47 / 1.7 / 4.8 | 0.23 / 0.85 / 3.0 | 0.04 / 0.11 / 0.52 | under 0.06 |
| Poisson arrivals | 0.61 / 3.0 / 12 | 0.28 / 1.5 / 11 | 0.05 / 0.32 / 2.1 | under 0.2 |
| a fifth of rows 0.01 after the last | 0.67 / 1.8 / 5.9 | 0.51 / 1.7 / 5.6 | 0.10 / 0.29 / 1.1 | under 0.11 |

On even steps at one weight the state goes on as if it had never stopped, to rounding.
Elsewhere the difference is the slope the state brought with it: 2.2.0 had let short
steps throw it, this build keeps it as it finds it and forgets it at the trend's
half-life, a factor of two each half-life. Over the first trend half-life after the
load the forecast's error is about what 2.2.0's would have been had it gone on (0.86 to
1.4 times it; 1.0 to 5.9 times the exact filter's on these clocks), and it reaches the
never-stopped model's (1.00 times the exact filter's) in about five trend half-lives.
No forecast is null that 2.2.0 served, and none is NaN.

At uneven weights (lognormal, of log standard deviation 1; 2 in the third line) the definition
changes on even steps too, a heavy row's slope no longer outweighing the history. The same
measurement (`review/load_table.py`, on the commit with the form counted by the clock alone, 48 states
a line, other draws than the table above):

| clock | first 200 clock units | 200 to 600 | 600 to 1,000 | past 1,000 |
|---|---|---|---|---|
| even, one weight | 5e-16 / 2e-15 / 4e-15 | 1e-15 / 3e-15 / 6e-15 | 9e-16 / 4e-15 / 1e-14 | 2e-15 / 1e-14 / 1e-14 |
| even, sigma 1 | 0.047 / 0.12 / 0.18 | 0.025 / 0.086 / 0.14 | 0.004 / 0.014 / 0.023 | under 0.003 |
| even, sigma 2 | 7.9 / 220 / 730 | 6.3 / 140 / 480 | 0.72 / 15 / 50 | 0.07 / 0.92 / 3.1 |
| Poisson arrivals, sigma 1 | 1.2 / 4.2 / 7.8 | 0.83 / 3.4 / 7.0 | 0.14 / 0.79 / 1.7 | under 0.12 |
| whole stamps, about 3 rows each, sigma 1 | 0.039 / 0.065 / 0.13 | 0.020 / 0.041 / 0.066 | 0.003 / 0.005 / 0.010 | none that late |

The large ones are 2.2.0's own slopes, thrown by a heavy row and saved: over the first 200 clock
units its error going on would have been 165 times the exact filter's at sigma 2 on even steps, the
loaded state's is 205, and a model of this build that never stopped has 1.15. Medians over the draws; on
the other lines the three are 1.14, 1.15 and 1.01; 8.0, 13 and 1.03; 1.23, 1.23 and 1.05. The first
forecast after the load was 2.2.0's to the bit in all 432 states of this run and none was null.

And the level's weight under a known or heuristic start, which a state of schema 75 or earlier holds as
a count of rows begun at one row of weight 1 a clock unit, and which is read from the load on as `A/u`,
`u = A/W`: the forecast at the load is the saved state's, and later ones move where the state's rows were
not of weight 1 one first step apart. Under a known start a `W` above `A/(1 − λ^T)`, more than the rows
can hold over the clock since the start, is cut to that. On the library (`review/level_library.py`: 24
states a line, saved by 2.2.0 after 60 rows, half-life 20 rows, 8 targets, the level's rms error over the
next 200 rows for 2.2.0 going on, the loaded state, and this build never stopped; then the largest move
of a forecast against 2.2.0's):

| start, rows | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| known, one row a unit, weight 1 | 0.174 | 0.174 | 0.174 | 4e-15 |
| known, hourly rows on a clock in seconds | 0.364 | 0.174 | 0.176 | 1.1 |
| known, sixty rows a unit | 0.339 | 0.404 | 0.190 | 0.42 |
| known, every weight 1,000 | 0.195 | 0.196 | 0.174 | 0.17 |
| known, every weight 0.001 | 0.361 | 0.180 | 0.174 | 1.0 |
| heuristic, hourly rows on a clock in seconds | 13.7 | 3.5 | 1.4 | 32 |
| heuristic, every weight 0.001 | 12.5 | 4.0 | 1.7 | 33 |

The heuristic start's own error is its slope, a line through ten rows.

And a seasonal value's weight under those starts, which such a state holds, for a phase it has learned, as a
count begun at one row of weight 1 a visit, and for a phase it has not, as unset: an unset one begins at the
weight a bucket carries at the level's rate, and under a known start a learned one above that is cut to it
where a bucket's rows weigh less than one of weight 1; the forecast at the load is the saved state's, and
later ones move where the state's rows were not one of weight 1 a bucket.

On the library (`review/season_library.py`: six phases, level half-life 2 seasons, seasonal 3, 24 states a
line, saved by 2.2.0 after 3 seasons under a known start and 6 under a heuristic one; the error of the
forecast's signal over the next 3 seasons, then the rest, for 2.2.0 going on, the loaded state, and this
build never stopped; then the largest move of a forecast against 2.2.0's). The first forecast after the
load moved in no line, and none was null:

| start, rows a bucket, weight | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| known, 1, 1 | 0.433, 0.446 | 0.433, 0.446 | 0.433, 0.446 | 7e-15 |
| known, 3, 1 | 0.357, 0.331 | 0.359, 0.335 | 0.340, 0.328 | 0.082 |
| known, 12, 1 | 0.253, 0.268 | 0.255, 0.279 | 0.258, 0.250 | 0.13 |
| known, 1, 1,000 | 0.777, 0.686 | 0.815, 0.865 | 0.433, 0.446 | 0.59 |
| known, 1, 0.001 | 0.613, 0.738 | 0.456, 0.438 | 0.433, 0.446 | 2.5 |
| known, 3, 0.001 | 0.617, 0.903 | 0.387, 0.323 | 0.340, 0.328 | 2.9 |
| heuristic, 3, 1 | 0.454, 0.433 | 0.458, 0.453 | 0.546, 0.507 | 0.10 |
| heuristic, 12, 1 | 0.332, 0.260 | 0.338, 0.277 | 0.445, 0.341 | 0.11 |
| heuristic, 1, 0.001 | 3.72, 5.51 | 3.20, 2.18 | 0.905, 0.695 | 11 |

The additive form; the multiplicative and the damped ones are within 0.02 of it but at weight 1,000, where the
damped one's figures are lower throughout (0.695, 0.565; 0.713, 0.632). Largest moves of a fresh fit, all
forms: 4.5 under a known start, 13 under a heuristic one.

**A cost the owner should know**: a heuristic start over several rows of weight 1 a bucket forecasts worse than
2.2.0 does, by a fifth to a third of the error in the seasons after it. Its states are estimates from the first
five seasons or so, the new weights take them for a long history, and 2.2.0's were too light there by luck.

The choice: the trend is kept and its weight converted. The alternatives, not taken:
to start a loaded trend again from 0, which throws away a good slope on every even
clock to cure a bad one on uneven ones, and the state cannot say which it holds; and
to keep the old recursion for old states, which needs a flag in the state and keeps
the fault.

The relaxation: the kept `holt` fixtures of schemas 61 to 75 go on under the new definition in place of to
the bit. Each loads, serves the frozen first forecast to the bit, gives no null the frozen rows do not and
the same `weight_sum`, and re-saves bytes that load back the same and go on to the bit. The largest move
over the 16 rows after the save, absolute:

| case | 61, 62, 63 | 64, 67 | 72, 75 |
|---|---|---|---|
| `holt` | 5.9e-3 | 6.1e-3 | 6.1e-3 |
| `holt_inf` | | 0 | 0 |
| `holt_trending` | | | 2.7e-2 |
| `holt_known_horizons` | | | 4.9e-2 |
| `holt_season_add` | | | 7.4e-3 |
| `holt_season_mul_damped` | | | 4.1e-3 |
| `holt_heuristic` | | | 3.6e-3 |
| `holt_heuristic_holding` | | | 3.4e-3 |

The current set (schema 76, in no release) is to be regenerated, once this is granted, for `holt` (3.4e-3),
`holt_trending` (2.2e-2), `holt_inf` (its forecasts 0; the trend's weight in its bytes) and
`holt_heuristic_holding` (3.4e-3), and for `holt_heuristic`, `holt_known_horizons`, `holt_season_add` and
`holt_season_mul_damped`, which this build refuses: they hold a count of rows where a share in `[0, 1]` is
kept now, and only a development build wrote that schema. Two fixtures are new, `holt_slopes_by_rows` and
`holt_known_slopes_by_rows`: a trend weight of an earlier release, loaded and saved before a row is learned.
`holt_golden` moves by up to 9.4e-2 and `the_arithmetic_is_pinned_to_the_bit` by its bits; both are to be
pinned again (their streams have uneven steps and weights). In `crates/rheon-polars` one fixture moves,
`bank_plan525`, whose `holt_kh` is a known start, in the current set and in schema 72's.
`crates/rheon-core/src/holt/uneven_tests.rs`, `start_tests.rs` and `season_tests.rs`,
`tests/test_holt_uneven_clock.py` and `tests/test_holt_seasonal_start.py` hold the new definition, and
`tests/test_released_state.py` has its entry, marked as waiting for the grant.

## For the user, in plain words

`holt` has a fault in 2.2.0: on a clock with uneven steps (event timestamps), a row
that comes very soon after the last one swings the trend, and forecasts can be off by
tens to hundreds of noise standard deviations, or by 1e300 on bursty clocks. The fix
changes how the trend is formed: it is now the level's total move divided by the total
clock it took, so a short step counts for little. On a clock of even steps at one
weight nothing moves beyond rounding (0 to 13 ulps). On uneven clocks forecasts move,
because the old ones were wrong: measured against the exact Kalman filter of the model
the half-lives describe, the new error is within 1% of the best possible on clocks without
shared stamps or long gaps and 3 to 9% above it with them, where 2.2.0's was 1.2 to
hundreds of times it, and unbounded on bursty clocks. (At one weight; see 3.)

Three things you should know before saying yes.

1. **Saved 2.2.0 models.** They load, and the first forecast after loading is exactly
   the one 2.2.0 would have given. On an even clock they go on as if never stopped. On
   an uneven clock the saved model carries the slope 2.2.0 had, which may already be
   thrown; the new build does not repair it at the load (the state does not say whether
   its slope is good), it forgets it at the trend's half-life. So for about one trend
   half-life a loaded model is roughly as wrong as 2.2.0 would have stayed, and after
   about five it matches a model that never stopped. Someone with an uneven clock who
   can refit from data should.
2. **Where 2.2.0 was better.** Where the true slope turns faster than the trend
   half-life allows and the steps are only mildly uneven (uniform, lognormal, gamma),
   2.2.0's fault acted like a shorter trend half-life and its forecasts were 3 to 18%
   better. The cure for such data is a shorter `trend_half_life`, not the old fault.
3. **Uneven weights move too, also on an even clock** (if the review's first required
   change is taken). In 2.2.0 a heavy row's slope outweighed the whole history: with
   lognormal weights on an even clock its error was 1.2 times the exact filter's at
   sigma 1 and 17 times at sigma 2. With the trend's weight read from the clock alone
   it is 1.00 and 1.20. This is the same fault seen from the weights' side; it was not
   in the original finding.

The known and heuristic starts also move on an even clock whose step is not one clock
unit (up to 13% of a forecast in my run, 33% in the author's), because their trend's
weight used to start as if the rows were one clock unit apart. The new start is right
to within half a step's decay. The level's weight in those starts has the same fault
and is still there: hourly rows on a clock in seconds forecast with an error of 8.1
where the same rows on a clock in hours give 1.55 (2.2.0: 8.8).
