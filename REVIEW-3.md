**From the coordinator.** The short re-review of b58cd62de. Build both required changes, each with a test seen to fail first, then the closing run and "Done:". The answer to your question: before 2.3.0, with the cap `c = min(s, sqrt(3) half-life / ln 2)`; not the settled-clock share. State the derivation in the docs from first principles (no plan or review cited), test both sides of the cap and that a step under it keeps every bit, and correct the CHANGELOG figures that move. Delete this file in your last commit.

---

## 10. Re-review of b58cd62de (2026-12-24)

Built b58cd62de (`pkg_tip`); scripts in `sim/` and `sim2/`.

**B, both halves.** `sim/saved.py tip SV_ SX_` (`sim/saved_tip.log`): 114 cases, none refused, first
forecast after the load 0 in all, null patterns the same, a re-save goes on to the bit. Rms error over
forecasts 11-50 / 51-200 after the load, 2.2.0 going on ; fe77049de ; b58cd62de:

| 2.2.0 state, saved after 15 rows | 2.2.0 going on | fe77049de | b58cd62de |
|---|---|---|---|
| known, 60 rows a clock unit | 0.986 / 0.356 | 1.555 / 1.306 | 0.988 / 0.356 |
| known, weights 1,000 | 0.515 / 0.203 | 0.961 / 0.733 | 0.515 / 0.203 |
| known, weights 30 | 0.307 / 0.211 | 0.404 / 0.329 | 0.308 / 0.211 |
| heuristic, 60 rows a clock unit | 1.310 / 0.469 | 1.853 / 1.190 | 1.230 / 0.409 |

Unit-step known states are where they were (2e-15 to 7e-15).

**B, what is left** (`sim/nulls_lead.py tip`): `fixed_slope_clock` reads the clock the rows covered
from `at - s`, the stream's clock, so a target whose first values were null counts the nulls' clock as
its rows'. 2.2.0, `start="known"`, 60 rows a clock unit, the first targets null, saved 15 learned rows
on; forecasts 11-50 / 51-200 / 201-600 after the load:

| leading nulls | 2.2.0 going on | loaded by b58cd62de | b58cd62de never stopped |
|---|---|---|---|
| 0 | 0.978 / 0.397 / 0.184 | 0.979 / 0.398 / 0.184 | 0.199 / 0.183 / 0.183 |
| 60 (1 clock unit) | 1.218 / 0.398 / 0.185 | 1.831 / 1.187 / 0.209 | 0.188 / 0.185 / 0.185 |
| 600 | 1.321 / 0.433 / 0.186 | 2.264 / 1.916 / 0.326 | 0.202 / 0.210 / 0.191 |
| 6000 | 1.531 / 0.487 / 0.193 | 2.589 / 2.201 / 0.368 | 0.290 / 0.416 / 0.327 |

The target's own clock is in the pair `q` is read from: 2.2.0's `count - rows` is what is left of the
weight the trend began with, `lam_b^T/(1 - lam_b^first_step)`, `T` from that target's first learned row.
The marker holds one number and this needs two (`q` and that clock, until the step is known).

**The gap.** `sim2/gapq.py` holds the warm recursions by rows (2.2.0) and by the clock (the branch);
`sim2/check_gapq.py` holds them to the 2.2.0 build and to b58cd62de on even, gap, Poisson and
burst-and-step clocks (largest difference 1e-10 on forecasts of size 5e3). Truth: level half-life 20,
trend 80, the model those half-lives are the steady state of, in continuous time (the slope a Wiener
process through the gap), noise sd 1. `kf` is the exact Kalman filter with the true variances.

One gap at row 300; rms error over forecasts 11-50 / 51-200 / 201-600 after it (`sim2/capk.py`):

| gap, trend half-lives | 2.2.0 | branch | step capped at sqrt 3 settled clocks | capped at 1 (about the builder's form) | exact filter |
|---|---|---|---|---|---|
| 3 | 0.548/0.366/0.188 | 0.235/0.191/0.188 | 0.235/0.191/0.188 | 0.241/0.198/0.188 | 0.232/0.189/0.187 |
| 10 | 1.429/0.560/0.191 | 0.230/0.210/0.197 | 0.236/0.209/0.191 | 0.248/0.221/0.190 | 0.228/0.194/0.190 |
| 30 | 1.393/0.551/0.188 | 0.244/0.278/0.232 | 0.245/0.240/0.190 | 0.252/0.242/0.189 | 0.239/0.206/0.188 |
| 100 | 1.443/0.559/0.189 | 0.298/0.432/0.379 | 0.296/0.316/0.196 | 0.302/0.295/0.192 | 0.271/0.213/0.188 |
| 1000 | 1.487/0.578/0.189 | 0.675/1.306/1.373 | 0.633/0.815/0.256 | 0.611/0.682/0.215 | 0.350/0.219/0.188 |

Over all of forecasts 2-600 after a gap of 1,000 half-lives: 2.2.0 0.52, branch 1.31, capped 0.49,
exact 0.22; at 100: 0.51, 0.39, 0.25, 0.21. The builder's form itself, `(1 - lam_b^s)` of a settled
clock (`aged` in `gapq.py`), is within 0.01 of the cap at 1 in every band.

Clocks whose long steps recur, forecasts 101 on (`sim2/capk.py`, `sim2/sparse.py`):

| clock (trend half-life 80) | 2.2.0 | branch | capped at sqrt 3 | capped at 1 | builder's form | exact filter |
|---|---|---|---|---|---|---|
| Poisson, mean step 40 | 10.7 | 0.9717 | 0.9721 | 0.9770 | 0.986 | 0.7228 |
| Poisson, mean step 150 | 18.5 | 1.979 | 2.052 | 2.169 | 2.148 | 1.643 |
| Poisson, mean step 400 | | 4.753 | 5.010 | 5.230 | | 4.507 |
| 5 rows, then a step of 300 | 28.7 | 0.9228 | 0.9414 | 1.084 | 1.121 | 0.8834 |
| 50 rows, then a step of 300 | 1.64 | 0.3854 | 0.3902 | 0.4262 | 0.4347 | 0.3699 |
| 5 rows, then a step of 3000 | 328 | 16.44 | 17.17 | 18.75 | 18.73 | 15.88 |
| 50 rows, then a step of 3000 | 15.7 | 5.778 | 5.645 | 5.858 | 5.855 | 5.016 |
| minute rows, nights of 1050, weekends | 1.063 | 0.9261 | 0.9014 | 0.9022 | 0.9021 | 0.8990 |
| even, step 300 | | 2.5378 | 2.5378 (1.5e-11 apart) | 2.5378 | | 2.2464 |

Short uneven steps (`sim2/unevenq.py`: uniform, lognormal, Poisson and bursty arrivals a unit apart,
weekends on daily rows): the cap changes no bit; the builder's form moves forecasts by 1e-3 of a noise
sd or less, to the same error.

Why. Under the model a mean slope over a stretch `s` differs from the slope now by variance
`q_b s/3 + q_l/s` (the slope's own walk, the level's), so what it tells rises as `s`, is most at
`s* = sqrt(3 q_l/q_b)`, which is `sqrt(3 (1 - 2 beta*/alpha))` settled clocks (142 clock units here) and
at most `sqrt 3` of them, 2.5 trend half-lives, and falls as `1/s` after. The clock `s` is right below
`s*` and wrong without bound above it: after one step of `G` the next rows' slopes count `1/G`, where
the model says the slope is then known worse than in the steady state, not better. A weight that fell
again would make the next dense rows' slopes count for nearly all, 2.2.0's fault after a gap (1.4 over
forecasts 11-50), since on the clock a dense row's slope always counts its step. So: hold it at the top.

Form: `c = min(s, sqrt 3 * half-life/ln 2)`; `V' = lam_b V + c`; the gain on the slope `c/V'`; the
saturated clock `c/(1 - lam_b)`. A step at or under 2.5 trend half-lives runs today's arithmetic.
