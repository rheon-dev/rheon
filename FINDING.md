# The finding, from the review of 2026-12-23
#### FLT-01: `holt` with a trend runs away on a clock with uneven steps: the slope weighs `Δlevel/step` at the row's weight whatever the step

- **Kind:** theory, accumulated decision
- **Severity:** High. The default configuration (`trend=True`, `start="warm"`) on a clock of
  Poisson arrivals gives a forecast RMSE of 3 to 107 where the noise is 1, and on a bursty
  clock predictions of 7e307 and an infinite RMSE; nothing is withheld and no reason is given.
- **Where:** `crates/rheon-core/src/holt.rs:812-835` (the textbook trend: `slope = (level −
  prev_level)·(1/s)`, folded at weight `w` into `V' = λ_b·V + w`); the same form in the fixed
  starts, `crates/rheon-core/src/holt/ets.rs` (`b' = h·(l' − l)·φ^s/φ_s + …`, `h = w/(λ_b·W_b +
  w)`). Builder: `holt(...)`, every setting with `trend=True` and a `clock`.
- **What happens:** Each learned row turns the move of the level into a slope, `(l' − l)/s`, and
  averages it into the trend with the row's weight `w`, the same for a step of `1e-4` clock
  units as for a step of 10. The level's move is `g·e`, of which the noise's part does not
  shrink with the step, so a slope measured over a step `s` carries noise of variance about
  `g²σ²/s²`. A weighted mean that gives such an observation the weight of any other is
  dominated by the shortest steps: one row a step `s` after the last moves the trend by
  `β·g·e/s`, and the next long step multiplies that by its length in `pred = l + b·s`. On an
  evenly spaced clock `s` is constant and the form is the textbook's; the defect needs only
  steps that differ by a few orders of magnitude, which timestamps of events do. The file's
  header claims the opposite ("an irregular clock is handled correctly instead of every row
  counting the same"): the half-lives are on the clock, the slope's observation weight is not.
- **Evidence:** `holt_proto.py` (newest build, the 2.2.0 build and the build of 2026-12-11:
  the library's column is identical in all three). 20,000 rows; the truth is a level that
  wanders (sd 0.05 per root clock unit), a slow sinusoidal slope of amplitude 0.02 per clock
  unit, and noise of sd 1; `half_life=50`, `trend_half_life` at its default (200), `gap_cap`
  far above every step; RMSE of `pred_y` over rows 1,000 on. "Written out" is the documented
  recursion in numpy from a warm start; "step-weighted" is the same recursion with the slope's
  weight `w·s` (`V' = λ_b·V + w·s`); the last column is `trend=False`.

  | clock (mean step 1) | seed | library, defaults | written out | step-weighted slope | `trend=False` | largest abs. prediction |
  |---|---|---|---|---|---|---|
  | regular | 0 | 1.137 | 1.137 | 1.137 | 1.471 | 36 |
  | uniform(0.5, 1.5) steps | 0 | 1.125 | 1.125 | 1.137 | 1.467 | 36 |
  | lognormal steps, sigma 1 | 0 | 1.068 | 1.067 | 1.134 | 1.460 | 36 |
  | Poisson arrivals | 0 | 106.6 | 106.6 | 1.133 | 1.475 | 1.4e3 |
  | Poisson arrivals | 1 | 3.34 | 30.2 | 1.127 | 1.449 | 165 |
  | Poisson arrivals | 2 | 12.2 | 12.2 | 1.143 | 1.466 | 156 |
  | Poisson arrivals rounded to 1 ms | 0 | 1.359 | 1.357 | 1.137 | 1.470 | 37 |
  | Poisson arrivals rounded to 1 ms | 1 | 1.490 | 1.490 | 1.130 | 1.471 | 343 |
  | bursty (gamma steps, shape 0.3) | 0, 1, 2 | inf | inf | 4.94, 1.132, 1.154 | 1.49, 1.45, 1.47 | 7e307 |

  The written-out recursion reproduces the library, so this is the estimator, not a slip in its
  code (on seed 1 of the Poisson clock the two differ, presumably through the library's line-fit
  warm-up on the early rows, which the written-out form does not have). On the regular clock the trend earns its place (1.137 against
  1.471 without it); on the Poisson clock the same model is 2 to 72 times worse than no trend. The fixed starts share it (`holt_ets.py`, part 3, a level with no slope on Poisson steps, three seeds): `start="heuristic"` 3.4, 802 and 2.9, `start="known"` the same, damped at a half-life of 200 2.4, 77 and 2.3, against 1.04 with `trend=False`.
  In `holt_clock.py` (which stops with an error of its own at its last clock case, after these rows), on a level with no slope at all, the Poisson clock gave RMSE 5.6, 796
  and 2.4 for three seeds against 1.05 with `trend=False`. On the owner's yardstick the
  forecast is off by tens to hundreds of noise standard deviations, a categorical failure.
- **How it got here:** The trend was a textbook `β` recursion on rows (2026-08-30); the review
  of 2026-09-12 made every gain a weighted mean so that weights count (commit `ddc9d915d`,
  2026-09-15, "holt's weighted means"), and the slope became a weighted mean of `Δlevel/s` at
  the row's weight. Two later repairs met the symptom at its far end and left the cause: a step
  below `2⁻¹⁰²⁴` is read as no clock, and a trend past the largest double is held (`holt.rs:
  808-866`, a review of 2026-11-23 and an earlier one), which is why the bursty stream stops at 7e307 and
  not at NaN. The tests that name an irregular clock use a noiseless line sampled every 5
  units (`holt.rs:1525`, `tests/test_holt.py:96`) or compare the code with the same recursion
  written out (`holt.rs:1105-1230`, `tests/test_holt_horizons.py:90`), so no test puts noise
  on uneven steps. The fixed forms inherited the same slope on 2026-11-24 (plan entry 488).
- **Since:** every build (the build of 2026-12-11 gives the same numbers); by the history, since
  2026-09-15.
- **A better answer:** A slope observed over a step `s` has precision proportional to `s²`
  (noise) or `s` (a drifting slope), never to 1. The smallest change is to weigh it by `w·s`:
  `V' = λ_b·V + w·s`, `b' = (λ_b·V·b + w·(l' − l))/(λ_b·V + w·s)`, the time-weighted mean of
  slopes, which telescopes to "total move over total clock", is bounded as `s → 0`, needs no
  special case at a tie, and is the present recursion to rounding wherever the step is
  constant (the regular row of the table: 1.137 both ways; a constant factor in `V` cancels).
  It changes outputs on every uneven clock, so it needs the state-continuation entry and a
  test with noise on Poisson steps. The fuller answer is the discounted least-squares line the
  warm-up already keeps (`line_fit_gains`), with decay, which is exact on any clock.
- **Checked:** run (newest build, 2.2.0 build, build of 2026-12-11) and derived
- **The lead's note:** Also filed as [STA-01](CROSS-CUTTING.md#sta-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-flt-01). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), part (b) of `lead_units_clock.py`: on Poisson arrival times the default `holt` has a root mean square error of 3.1 to 10.2 on a constant level with unit noise, 1.005 without the trend, and 1.03 to 1.05 with the stamps rounded to 0.01; the same under the newest build, the 2.2.0 build and the build of 2026-12-13. In the released 2.2.0.


# Its second, independent run
#### FLT-01: confirmed

- **Claim tested:** `holt` with its default trend on a clock with steps that differ by orders of magnitude (Poisson arrivals, bursty arrivals) gives forecasts several to hundreds of noise sds off, up to 7e307, with nothing withheld.
- **My run:** `flt01.py`, newest build; 20,000 rows, a level that wanders (sd 0.05 per root clock unit) plus the integral of a sinusoidal slope of amplitude 0.02 per clock unit, unit noise; `clock=`, `half_life = 50`, `gap_cap` above every step, `trend_half_life` at its default; root mean square of `pred - y` over rows 1,000 on, three seeds. Reference: the same model with `trend=False` on the same rows, and the same process on a regular clock.

  | clock (mean step 1) | with the default trend, seeds 71 / 72 / 73 | `trend=False` | largest absolute prediction |
  |---|---|---|---|
  | regular | 1.190 / 1.210 / 1.189 | 1.43 to 1.47 | 41 |
  | uniform(0.5, 1.5) steps | 1.191 / 1.164 / 1.182 | 1.42 to 1.47 | 38 |
  | lognormal steps, sigma 1 | 1.069 / 1.089 / 1.094 | 1.44 to 1.48 | 38 |
  | gamma steps, shape 2 | 1.104 / 1.106 / 1.102 | 1.45 to 1.48 | 34 |
  | Poisson arrivals (smallest step 4e-6 to 4e-5) | 4.06 / 4.77 / 537.6 | 1.43 to 1.46 | 7,650 |
  | Poisson arrivals rounded to 0.001 | 1.358 / 1.278 / 1.253 | 1.44 to 1.46 | 37 |
  | gamma steps, shape 0.3 | inf / inf / inf | 1.44 to 1.48 | 7.9e307 to 1.4e308 |

  Every row is served and no warning is raised. On the regular clock the trend earns its keep (1.19 against 1.45); on Poisson arrivals the same model is 3 to 370 times worse than no trend.
- **Variation:** no slope in the truth (seed 71): Poisson arrivals 4.11 against 1.04 without a trend, rounded arrivals 1.34 against 1.06, so on a level with no slope the trend costs 27% even at a clock resolution of a thousandth of the mean step. `half_life = 20`: Poisson arrivals 213.6, rounded 2.04 against 1.11. A clock with steps of 0.01 on a fifth of the rows and 1.25 otherwise: 1.14 to 1.16 overall but single predictions of 166 to 1,730 (and 1.34 against 1.11 at `half_life = 20`).
- **Mechanism:** read `crates/rheon-core/src/holt.rs:802-835`: `slope = (level - prev_level) * ri` with `ri = 1/s`, folded as `(held_b * trend + weight * slope) * rb`, `rb = 1/(held_b + weight)`: the weight is the row's, whatever the step. Matches the entry. I did not write the recursion out myself or test the step-weighted alternative the entry proposes.
- **Severity:** High, as filed. Event timestamps are the ordinary input for a clocked model, the default has the trend on, and the failure is a runaway.
- **Note:** the size is governed by the smallest step relative to the level's gain, so it is seed-dependent over two orders of magnitude (4 to 538 here, 3 to 107 in the entry). The bursty case reaches 1e308 because the gamma draw with shape 0.3 produces steps at the clock's last place; real clocks have a resolution, and at a resolution of a thousandth of the mean step the damage is 5% to 30% on the forecast error at `half_life = 50` (about double the error at `half_life = 20`) and not a runaway. So the categorical failure needs steps four or more orders of magnitude apart (a second-scale stream stamped in microseconds has six), and the entry's rounded-clock rows are the fairer picture of a millisecond feed.

