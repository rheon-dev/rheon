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

And the level's weight under a known start, which a state of schema 75 or earlier holds as a count of rows
begun at one row of weight 1 a clock unit, and which is read from the load on as `A/u`, `u = A/W`: the
forecast at the load is the saved state's, and later ones move where the state's rows were not of weight 1
one first step apart. A `W` above `A/(1 − λ^T)`, more than the rows can hold over the clock since the start,
is cut to that. On the library (`review/level_library.py`: 24 states a line, saved by 2.2.0 after 60 rows,
half-life 20 rows, 8 targets, the level's rms error over the next 200 rows for 2.2.0 going on, the loaded
state, and this build never stopped; then the largest move of a forecast against 2.2.0's):

| known start, rows | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| one row a unit, weight 1 | 0.174 | 0.174 | 0.174 | 4e-15 |
| hourly rows on a clock in seconds | 0.364 | 0.174 | 0.176 | 1.1 |
| sixty rows a unit | 0.339 | 0.339 | 0.190 | 3e-5 |
| every weight 1,000 | 0.195 | 0.195 | 0.174 | 2e-6 |
| every weight 0.001 | 0.361 | 0.180 | 0.174 | 1.0 |

And the trend's clock under that start, read young. A state of schema 75 counts its slopes by rows, and keeps
beside the count it holds, `V_n`, its rows' own, `n`. So `q = n/V_n` is the share of its slope that is the
rows', as `A/W` is of its level, and the slope is put on the clock at `(1 − λ_b^T)/q` of a settled one, at
most all of it, `T` the clock the rows covered, from that target's own first one: what is left of the count's start,
`V_n − n = λ_b^{T₁}/(1 − λ_b^{s₁})`, gives the step `s₁` it was learned over, leading nulls included. Past some 20 trend
half-lives that is lost in rounding, and the target's weight against the stream's and against `n` says it. The first row, whose slope was read over the clock unit before
it, stands for one of the rows' steps. On rows of weight 1 a unit apart `q = 1 − λ_b^T` and the clock is
settled, to rounding. `-q` is held in the state until the next learned row, and `1 − λ_b^T` in
`w_trend`, where `u = A/W` is formed again then (`holt_known_slopes_by_rows`). The
error of the forecast against the signal over rows 11 to 50, then 51 to 200, after the load
(`review/young_states.py`: level half-life 20 rows, trend 80, 120 series a cell; 2.2.0 going on, loaded):

| known start | saved after 1 row | 2 | 3 | 15 | 60 |
|---|---|---|---|---|---|
| unit steps, weight 1 | the same, moves 2e-15 | the same | the same | the same | the same |
| sixty rows a unit | 1.048, 0.480; 1.113, 0.505 | 0.908, 0.416; 0.936, 0.426 | 0.822, 0.367; 0.841, 0.373 | 1.017, 0.370; 1.018, 0.371 | 0.572, 0.231; 0.572, 0.231 |
| weight 1,000 | 0.676, 0.226; 0.705, 0.230 | 0.693, 0.222; 0.704, 0.223 | 0.661, 0.216; 0.667, 0.217 | 0.531, 0.210; 0.531, 0.210 | 0.237, 0.199; 0.237, 0.199 |
| weight 30 | 0.400, 0.212; 0.525, 0.229 | 0.381, 0.206; 0.441, 0.212 | 0.367, 0.188; 0.399, 0.190 | 0.323, 0.200; 0.324, 0.200 | 0.205, 0.190; 0.205, 0.190 |
| hourly rows in seconds | 0.125, 0.388; 0.147, 0.179 | 0.133, 0.343; 0.153, 0.179 | 0.144, 0.376; 0.148, 0.181 | 0.159, 0.364; 0.161, 0.184 | 0.267, 0.406; 0.194, 0.187 |
| weight 0.001 | 0.128, 0.340; 0.152, 0.181 | 0.143, 0.349; 0.148, 0.174 | 0.140, 0.296; 0.161, 0.186 | 0.185, 0.341; 0.150, 0.183 | 0.251, 0.318; 0.183, 0.179 |

Saved after 1,000 rows the largest move of a forecast is 7e-2 (hourly rows in seconds) and 2e-5 or less on the
first four lines. The first forecast after the load is 2.2.0's in every cell. A target that began with 60, 600 or
6,000 nulls at sixty rows a unit, saved 15 of its rows on: 1.263, 0.404 loaded and going on; 1.306, 0.422 the same;
1.111, 0.399 loaded and 1.085, 0.381 going on (`review/leading_nulls.py`). The first four lines are worse
than 2.2.0 going on by at most 1.31 times, weight 30 after one row: its level is read at `u = A/W`, which goes
on as if as many such rows had come before the start.

And a seasonal value's weight under that start, which such a state holds, for a phase it has learned, as a
count begun at one row of weight 1 a visit, and for a phase it has not, as unset: an unset one begins at the
weight a bucket carries at the level's rate, and a learned one above that is cut to it where a bucket's rows
weigh less than one of weight 1; the forecast at the load is the saved state's, and later ones move where the
state's rows were not one of weight 1 a bucket.

On the library (`review/season_library.py`: six phases, level half-life 2 seasons, seasonal 3, 24 states a
line, saved by 2.2.0 after 3 seasons; the error of the forecast's signal over the next 3 seasons, then the
rest, for 2.2.0 going on, the loaded state, and this build never stopped; then the largest move of a forecast
against 2.2.0's). The first forecast after the load moved in no line, and none was null:

| known start, rows a bucket, weight | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| 1, 1 | 0.433, 0.446 | 0.433, 0.446 | 0.433, 0.446 | 7e-15 |
| 3, 1 | 0.357, 0.331 | 0.357, 0.331 | 0.340, 0.328 | 0.004 |
| 12, 1 | 0.253, 0.268 | 0.253, 0.268 | 0.258, 0.250 | 0.001 |
| 1, 1,000 | 0.777, 0.686 | 0.777, 0.686 | 0.433, 0.446 | 5e-5 |
| 1, 0.001 | 0.613, 0.738 | 0.456, 0.438 | 0.433, 0.446 | 2.5 |
| 3, 0.001 | 0.617, 0.903 | 0.387, 0.323 | 0.340, 0.328 | 2.9 |

The additive form; the multiplicative and the damped ones are within 0.02 of it but at weight 1,000, where the
damped one's figures are lower throughout (0.696, 0.565). Largest move of a fresh fit, all
forms: 4.5.

**The heuristic start, a part of its own.** Under `start="heuristic"` the fitted start is weighed by the rows
it was read from (the level by their weight, the trend by at most the clock its line spans, a seasonal value
by at most its visits' weight) in place of the weight of a long history, so every prediction after the first
served one moves, at one row of weight 1 a clock unit too, where it had been statsmodels'; a saved state's
values continue and its level's and trend's weights are read as its rows' own. The clock `T` since the start
is not in such a state, but the weight it began at is, `λ^T = (W − A)·(1 − λ)`. While that is above 1e-9 the
level is read at `W = A`, `u = 1`, the trend at the share `1 − λ_b^t` of a settled clock, `t = T` less the
first step, the clock from its first row (held below 0 until
the next learned row, a form frozen by `holt_heuristic_slopes_by_rows`), and light rows' seasonal weights are
cut as a known start's are; under it the state is a long history, read at `u = A/W`. The first forecast after
the load moved in no line and none was null. The same two scripts, 24 states a line, saved after 60 rows
without a season and after 6 seasons with one:

| heuristic start, rows | 2.2.0 | loaded | never stopped | largest move |
|---|---|---|---|---|
| no season, one row a unit, weight 1 | 1.65 | 1.21 | 0.345 | 1.9 |
| no season, hourly rows on a clock in seconds | 13.7 | 1.86 | 0.298 | 34 |
| no season, sixty rows a unit | 0.410 | 0.407 | 0.284 | 0.021 |
| no season, every weight 1,000 | 0.361 | 0.361 | 0.345 | 0.008 |
| no season, every weight 0.001 | 12.5 | 2.14 | 0.345 | 37 |
| season, one a bucket, weight 1 | 0.905, 0.695 | 0.862, 0.585 | 0.712, 0.472 | 0.42 |
| season, three a bucket, weight 1 | 0.454, 0.433 | 0.446, 0.412 | 0.435, 0.365 | 0.10 |
| season, twelve a bucket, weight 1 | 0.332, 0.260 | 0.330, 0.257 | 0.363, 0.259 | 0.024 |
| season, one a bucket, weight 1,000 | 0.704, 0.592 | 0.703, 0.591 | 0.712, 0.472 | 0.008 |
| season, one a bucket, weight 0.001 | 3.72, 5.51 | 1.99, 0.568 | 0.712, 0.472 | 14 |

For the user: 2.2.0's docs promise that every prediction under `start="heuristic"` is statsmodels'. That is
withdrawn: the fitted states and the first forecast are, and statsmodels' whole recursion is had by handing its
states to `start="known"`. The oracle grid `holtwinters_heuristic` narrows to those, its six cases retired in
`oracles.toml` and six new ones in their place. What it buys is above. What it costs
against 2.2.0 (`review/costs.py`): the first season served at 1.35 times the error with twelve rows of weight
1 a bucket, 1.17 with three, 1.25 at lognormal weights; 1.4 times over the first ten forecasts without a trend
at every weight 1,000; up to 3% over the first two seasons where the half-lives are short beside the held rows;
and a wild value just after the start moves the next forecast 3.4 times as far. Saved 15 rows in (rows 11 to 50
and 51 to 200 after the load; 2.2.0 going on, then loaded): unit steps 2.104, 1.543 and 0.964, 0.343; sixty
rows a unit 1.331, 0.459 and 1.244, 0.396; weight 1,000 0.849, 0.319 and 0.825, 0.306.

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
| `holt_season_add` | | | 7.3e-3 |
| `holt_season_mul_damped` | | | 4.1e-3 |
| `holt_heuristic` | | | 7.0e-3 |
| `holt_heuristic_holding` | | | 3.4e-3 |

The current set (schema 76, in no release) is to be regenerated, once this is granted, for `holt` (3.4e-3),
`holt_trending` (2.2e-2), `holt_inf` (its forecasts 0; the trend's weight in its bytes) and
`holt_heuristic_holding` (3.4e-3), and for `holt_heuristic`, `holt_known_horizons`, `holt_season_add` and
`holt_season_mul_damped`, which this build refuses: they hold a count of rows where a share in `[0, 1]` is
kept now, and only a development build wrote that schema. Three fixtures are new, `holt_slopes_by_rows`,
`holt_known_slopes_by_rows` and `holt_heuristic_slopes_by_rows`: a trend weight of an earlier release, loaded
and saved before a row is learned.
`holt_golden` moves by up to 9.4e-2 and `the_arithmetic_is_pinned_to_the_bit` by its bits; both are to be
pinned again (their streams have uneven steps and weights). In `crates/rheon-polars` one fixture moves,
`bank_plan525`, whose `holt_kh` is a known start, in the current set and in schema 72's.
`crates/rheon-core/src/holt/uneven_tests.rs`, `start_tests.rs`, `season_tests.rs` and `heuristic_tests.rs`,
`tests/test_holt_uneven_clock.py` and `tests/test_holt_seasonal_start.py` hold the new definition, and
`tests/test_released_state.py` has its entry, marked as waiting for the grant.

**A long step's slope is capped.** A slope over a step `s` counts `c = min(s, √3·h_b/ln 2)`, about 2.5 trend
half-lives, `V' = λ_b·V + c`. The mean slope over `s` misses the slope at its end by `q_b·s/3 + q_l/s`, least at
`√(3·q_l/q_b)`, which is at most `√3` settled clocks for the drift any two half-lives are the steady state of.
A step up to the cap keeps every bit. Late after a gap of 30 or 100 trend half-lives the error over forecasts 201 to 600
is 1.01 to 1.03 times 2.2.0's, and after 1,000 it is 1.00 where the series stood still and 1.4 where its trend
drifted on through the gap (`review/costs.py gap`, 192 series a line; uncapped 1.5 and 7.7). The 50 forecasts
after the gap have about half 2.2.0's error or less.

## For the user, in plain words

`holt` has a fault in 2.2.0: on a clock with uneven steps (event timestamps), a row
that comes very soon after the last one swings the trend, and forecasts can be off by
tens to hundreds of noise standard deviations, or by 1e300 on bursty clocks. The fix
changes how the trend is formed: it is now the level's total move divided by the total
clock it took, so a short step counts for little. On a clock of even steps at one
weight nothing moves beyond rounding (0 to 13 ulps). On uneven clocks forecasts move,
because the old ones were wrong: measured against the exact Kalman filter of the model
the half-lives describe, the new error is within 1% of the best possible on clocks without
shared stamps or long gaps and 1 to 9% above it with them, where 2.2.0's was 1.2 to
hundreds of times it, and unbounded on bursty clocks. (At one weight; see 3.)

Four things you should know before saying yes.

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
to within half a step's decay. The level's and the season's weights in those starts had the
same fault and the same cure: under a known start hourly rows on a clock in seconds go from
an error of 0.330 to 0.176, the same as on a clock in hours.

4. **`start="heuristic"` is no longer statsmodels' after its first forecast** (the part of
   its own above). It is a separate decision: its commits can be left out.
