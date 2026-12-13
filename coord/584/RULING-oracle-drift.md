# RULING: the 15 oracle-ledger drifts of `oracles.py release-check 2.1.0` (cc-D, 03d2579e9)

2026-12-02. Read-only: no build, no cargo, no tracked file edited. Scripts, per-seed values and outputs are in
`.claude/coord/584/drift-evidence/`.

## Decision

**All 15 are signed off. None shows a fix that is wrong or incomplete.** Each number that moved is a tail statistic
(the worst of 50 seeds or of 10 orders, once a p95 of 50) or, for kalman, a quantile whose ideal of 1 no correct
estimate can reach. Seed by seed, no distribution moved against the build.

| group | keys | decision |
|---|---|---|
| K | `second_opinion_grids.kalman_share_p_se.y0_q01_ratio` / `y1_q01_ratio`, `.p95` and `.worst` (4) | sign off |
| S1 | `convergence.sgd_squared.wild_inf_at_2000.worst`, `wild_inf_at_8000.worst` (2) | sign off |
| S2 | `learning_rate.libsvm_passes.abalone_sgd_inv_scaling_pass_1..3`, `.p95` and `.worst` (6) | sign off |
| S3 | `learning_rate.schedules.sgd_quantile_0p9_inv_scaling_at_1000.worst`, `at_10000.worst` (2) | sign off |
| S4 | `convergence.sgd_quantile.break_level_at_12.p95` (1) | sign off |

Two things for the coordinator beside the sign-offs, neither gating them:

1. Two recorded `[[raised]]` reasons describe a worst-seed move as if it were the fix's effect on every seed (S2's
   "each pass's excess loss reads about 13% higher"; S3 and S4's "the later marks move by 5 to 12%"). The sign-off
   texts below say what was measured. Correcting the `[[raised]]` texts is optional.
2. Two metrics measure less than they could (K's quantile ideals, S1's gap to a contaminated oracle). A test-only
   follow-up is specified for each under "Follow-ups". Neither removes the need for today's sign-off.

## What the comparison rests on

- **New build**: slot 2's `python/rheon/_rheon.abi3.so`, built 17:47 today. `find crates -name '*.rs' -newer` lists
  only `dcc/tests.rs`, so it is head 03d2579e9's Rust for kalman and sgd.
- **Old build**: the main checkout's `polars_online` 1.6.0 extension, built 2026-11-18 19:54 from the 1.6.0 release
  tree. Between it and v2.0.0, `sgd.rs`, `warmup.rs` and `kalman.rs` changed by the rename only. I did not take that
  on trust: it reproduces v2.0.0's ledger for every one of the 15 numbers to the printed digits (table below), and
  slot 2's build reproduces cc-D's ledger the same way, on darwin-arm64.
- Every design is transcribed from the tests at cc-D. Two first transcriptions drew longer streams than the tests do
  (the generator's draws depend on the length); they are kept as "50 other streams of the same design" and labelled.

`summary_all.out` (the ledger's own summary: worst gap, nearest-rank p95):

| case | stat | 1.6.0 build | cc-D build | move | seeds' mean | seeds' median | per-seed new/old (median; range; worse) |
|---|---|---|---|---|---|---|---|
| sgd_squared.wild_inf_at_2000 | worst | 18.7262 | 26.2483 | +40.2% | +0.9% | −0.4% | 1.000; 0.80..1.47; 17/50 |
| sgd_squared.wild_inf_at_8000 | worst | 4.9441 | 6.31843 | +27.8% | +0.9% | −0.3% | 1.000; 0.78..1.48; 19/50 |
| sgd_quantile.break_level_at_12 | p95 | 0.031926 | 0.0362264 | +13.5% | +2.0% | +2.5% | 1.020; 0.22..2.29; 26/50 |
| abalone_sgd_inv_scaling_pass_1 | worst = p95 | 0.397802 | 0.455988 | +14.6% | −6.1% | −11.3% | 1.078; 0.43..1.45; 6/10 |
| abalone_sgd_inv_scaling_pass_2 | worst = p95 | 0.36907 | 0.417747 | +13.2% | −7.9% | −19.9% | 1.123; 0.42..1.41; 6/10 |
| abalone_sgd_inv_scaling_pass_3 | worst = p95 | 0.330394 | 0.368108 | +11.4% | −7.7% | −22.0% | 1.087; 0.44..1.31; 6/10 |
| sgd_quantile_0p9_inv_scaling_at_1000 | worst | 0.0307295 | 0.038734 | +26.0% | −1.3% | +0.1% | 0.930; 0.53..1.70; 21/50 |
| sgd_quantile_0p9_inv_scaling_at_10000 | worst | 0.00146736 | 0.00163477 | +11.4% | +0.5% | −2.8% | 0.998; 0.56..1.32; 24/50 |
| kalman y0_q01_ratio (gap to 1) | worst / p95 | 0.0365 / 0.0357 | 0.0564 / 0.0552 | +54% | see K | | |
| kalman y1_q01_ratio (gap to 1) | worst / p95 | 0.0345 / 0.0299 | 0.0547 / 0.0500 | +59% / +67% | see K | | |

---

## K. kalman `share_p` standard errors against filterpy: the 1% quantile's ratio (4 numbers)

**Sign off.** Reason text for the four `[[signoff]]` entries (version "2.1.0"):

> the ratio is sqrt(sigma^2_j estimated / r_j) on every row (the three coefficients' ratios agree to 3e-15), and the estimate is now the model's: the bank's standard errors equal filterpy's times the root of the EW mean of filterpy's own e^2 r / S to 1.2e-3 from row 2,000 (3e-4 from 3,000), where 2.0.0's stood up to 2.5% above it. An unbiased estimate over the 1,443 rows a half-life of 500 weighs has a ratio of standard deviation 0.0186, so its 1% quantile reads 0.969 a seed and the worst of 50 seeds' gap 0.051 to 0.071 (the 5% and 95% points over 20,000 simulated streams of chi-square(1) draws): 0.056 and 0.055 measured. 2.0.0's 0.037 and 0.035 are below what an unbiased estimate reads, held there by its bias of +2.0%, which the 99% quantile paid (its gap 0.096 to 0.072). The ideal of 1 is the median's, not a quantile's

### What the oracle computes, and what the ratio is

The test (`tests/test_second_opinion_grids.py`, `test_each_targets_se_is_its_own_filters_over_fifty_seeds`) draws two
targets from the model itself: coefficients walking at `q = r (ln 2 / 50)²` a row, noise `r` of 0.01 and 1. filterpy
runs each target's own filter at the true `R = r`, `Q = q I`, `P0 = r I`, so its `P_j = r_j P̃`, with `P̃` the
Riccati recursion at unit noise. The bank, in units of the noise, keeps the same `P̃` (its derived drift is
`(ln 2 / 50)²`, and its prior washes out) and reads target `j`'s covariance as `σ̂²_j P̃`. So

```
ratio_t = se_bank / se_filterpy = sqrt(σ̂²_j,t / r_j)      for all three coefficients of a row
```

Measured: the three coefficients' ratios on a row differ by at most 3e-15. The grid therefore measures one thing,
the noise estimate against the true noise, through time: its median, 1% and 99% quantiles over rows 2,000 to 6,000.

### What the right estimate is

The true-noise filter's innovation is `e_t ~ N(0, r s_t)`, `s_t = z' P̃⁻ z + 1`, and the innovations of a correctly
specified filter are independent. So `e_t² / s_t` is `r χ²₁`, one draw a row, and its EW mean is unbiased for `r`
(West and Harrison §4.5's estimate, M1-2's fix). 2.0.0's EW mean of `e_t²` has expectation `r E[s_t]`: measured
on these streams the mean of `e²/r` is 1.042, so its standard errors read 2.0% high.

Both are confirmed on the builds (`kalman_ratio.out`, `kalman_ratio_old_build.out`):

| | 1.6.0 build | cc-D build | exact estimate from filterpy's innovations |
|---|---|---|---|
| y0 median ratio: seeds' mean; worst | 1.0199; 1.0441 | 0.9985; 0.9689 | 0.9986; 0.9689 |
| y0 q01 ratio: seeds' mean; worst | 0.9897; 0.9635 | 0.9687; 0.9436 | 0.9690; 0.9437 |
| y0 q99 ratio: seeds' mean; worst | 1.0524; 1.0959 | 1.0302; 1.0721 | 1.0305; 1.0724 |
| y1 median; q01; q99 (worst) | 1.0398; 0.9655; 1.0843 | 0.9730; 0.9453; 1.0610 | 0.9730; 0.9453; 1.0610 |
| bank se ÷ (filterpy se × sqrt(exact estimate / r)), largest gap to 1 from row 2,000 | 2.5e-2 | 1.2e-3 (y0), 4.4e-5 (y1) | |

The cc-D build's numbers are the exact estimate's, seed for seed. (The 1.2e-3 left on y0 is the two filters' starts:
filterpy's proper prior at 0 against the bank's diffuse intercept, fading at the half-life; 3e-4 from row 3,000.)

### Is 1 the right target?

For the median, yes: an unbiased estimate's median ratio is 0.9998. For the 1% and 99% quantiles, no. The EW mean at
a half-life of 500 weighs `(1 + λ) / (1 − λ) = 1,443` rows, so `σ̂²/r` has a relative standard deviation of 3.7% and
the ratio 1.86%, whatever the estimator's quality. `kalman_q01_theory.out` (20,000 streams of iid χ²₁ through the
same EW mean, summarized as the ledger does):

| statistic of an exactly unbiased estimate | a seed's value | worst gap of 50 seeds (5%..95%) | p95 gap of 50 (5%..95%) |
|---|---|---|---|
| median ratio | 0.9998 ± 0.011 | 0.027 (0.020..0.035) | 0.021 (0.017..0.025) |
| 1% quantile | 0.9688 ± 0.013 | 0.061 (0.051..0.071) | 0.052 (0.046..0.059) |
| 99% quantile | 1.0317 ± 0.013 | 0.063 (0.053..0.075) | 0.054 (0.047..0.061) |

cc-D's 0.0564/0.0552 (y0) and 0.0547/0.0500 (y1) sit inside the unbiased range. 2.0.0's 0.0365/0.0357 and
0.0345/0.0299 sit below its 5% point: a 1% quantile that close to 1 is reachable only by an estimate biased upward.
The bias shifted the whole distribution up by 2.0% (0.9437 × 1.021 = 0.9635), which flattered the lower quantile and
cost the upper one the same amount. The `[[raised]]` reason already says this correctly.

So the drift is the right consequence of a correct fix, and "further from 1" is the metric's reading of an
unreachable ideal.

---

## S1. `sgd` squared, three targets 1e4 off in the first three rows, no decay (2 numbers)

**Sign off.** Reason text for the two `[[signoff]]` entries:

> the worst seed (22) moved away from least squares because it moved toward the truth: least squares on these rows is itself 23.9 off the truth at 2,000 rows (three targets 1e4 off put 3e4 / n in its intercept), and the fit's gap to the truth there fell from 5.14 to 2.38 (1.22 to 0.55 at 8,000 rows). Seed by seed the gap to least squares is unchanged (median ratio 1.000, quartiles 0.998 and 1.001, 17 of 50 seeds higher, the p95 17.18 to 17.04, the mean +0.9% with a paired standard error of 1.6%) and the median gap to the truth falls from 5.23 to 4.23. In 47 of 50 seeds the number is the intercept's: the oracle's own 3e4 / n beside a fit within 0.22 of the truth. All of it is what the first rows leave and falls as 1 / n (26.2 to 6.3 from 2,000 to 8,000 rows; on 50 other streams 2.1 times 3e4 / n at every mark to 128,000 rows), so the drift's share is the same at every row count and its size falls as 1 / n

### Evidence (`cmp_wild.out`, `wild_seeds.out`, `cmp_wild128k.out`)

The case records `max_i |coef_i − OLS_i|`, OLS fitted to the same rows, the three wild ones included.

- **The metric's floor is the oracle's own displacement.** OLS's intercept is 14.98 off the truth at 2,000 rows and
  3.75 at 8,000 (`3e4 / n`). The fit's intercept is 0.22 and 0.024 off. The largest coefficient gap is the
  intercept's in 47 of 50 seeds (43 on the 1.6.0 build), and the seeds' median gap (14.9, 3.75) is that `3e4 / n`. A
  fit exactly at the truth would read 15.1 and 3.76 (median), 23.9 and 5.77 (worst).
- **Seed 22**, the ledger's worst on both builds at 2,000 rows:

  | seed 22, 2,000 rows | intercept, x0, x1 | to OLS | to truth |
  |---|---|---|---|
  | OLS on the rows | 16.13, −21.87, 5.76 | | 23.87 |
  | 1.6.0 build | 1.40, −3.14, 4.12 | 18.73 | 5.14 |
  | cc-D build | 1.09, 4.38, −3.32 | 26.25 | 2.38 |
  | truth | 1, 2, −1 | | |

  The old fit's slope error happened to point the way OLS's does; the new one is half as far from the truth.
- **Gap to the truth over the seeds**: median 5.23 → 4.23, mean 6.29 → 5.75 (−8.5% ± 6.4% paired), p95 16.7 → 15.7,
  closer to the truth than OLS in 48 of 50 seeds (47 before). Its worst seed is another one (3) and is higher,
  17.8 → 25.6: each seed's slope error along the slow direction is set by its first two dozen rows, and the cap and
  the warm-up's switch redraw it seed by seed (a seed's ratio runs from 0.44 at its 10% point to 1.44 at its 90%
  point) around a median of 0.93.

### "Washing out as 1/n", checked at the later rows

The claim holds for the size and should not be read as the share vanishing. On 50 other streams of the same design
drawn to 128,000 rows, the worst seed's gap times `n / 3e4` is 1.99, 1.99, 2.00, 2.00 on the 1.6.0 build and 2.09,
2.08, 2.10, 2.10 on cc-D at 2,000, 8,000, 32,000 and 128,000 rows: a pure `1/n` quantity on both, 5% apart at every
mark. The whole number is the transient, so a change in its amplitude persists as a share at every row count and
vanishes as a size. The ledger's +40% at 2,000 against +28% at 8,000 is not the drift decaying: the 1.6.0 build's
worst seed is 22 at 2,000 and 49 at 8,000. Seed 22 alone reads 1.40 times at 2,000 and 1.39 times at 8,000
(4.56 → 6.32). That is consistent with a transient, and with nothing else.

---

## S2. `sgd` `inv_scaling` on abalone, passes 1 to 3 (6 numbers; with ten orders the p95 is the worst)

**Sign off.** Reason text for the six `[[signoff]]` entries:

> the worst of the ten orders (order 0, the worst in 2.0.0 too) reads 14.6, 13.2 and 11.4% higher after passes 1 to 3 and 1.6% higher after 16; the mean over the orders is 6 to 8% lower after each of the first twelve passes (4% after 16) and the median 11 to 22% lower after passes 1 to 3 (an order reads 0.43 to 1.45 times 2.0.0's after pass 1, six of ten higher). By the whole set's moments the cap binds on 32 to 43 rows of the first pass, 7 to 14 of them at a gain past 2, where the uncapped step left the row's own residual larger than it found it, and on one row of each later pass (1 + |z|^2 = 564, a gain of 3.9, 2.9 and 2.4). AdaGrad's fit on the same orders, which no cap touches, moved under 3%. With ten orders the p95 is the worst order

### Evidence (`cmp_abalone.out`, `abalone_cap_rows.out`)

Excess MSE over the batch optimum (4.829), ten shuffled orders:

| pass | worst, 1.6.0 → cc-D | mean over orders | median over orders | orders higher |
|---|---|---|---|---|
| 1 | 0.3978 → 0.4560 (+14.6%) | 0.2277 → 0.2138 (−6.1%) | 0.1916 → 0.1700 (−11.3%) | 6/10 |
| 2 | 0.3691 → 0.4177 (+13.2%) | 0.1740 → 0.1603 (−7.9%) | 0.1535 → 0.1230 (−19.9%) | 6/10 |
| 3 | 0.3304 → 0.3681 (+11.4%) | 0.1415 → 0.1306 (−7.7%) | 0.1150 → 0.0897 (−22.0%) | 6/10 |
| 4 | 0.2952 → 0.3245 (+9.9%) | 0.1203 → 0.1108 (−7.9%) | 0.0914 → 0.0695 (−23.9%) | 5/10 |
| 8 | 0.2002 → 0.2121 (+5.9%) | 0.0773 → 0.0711 (−8.1%) | | 4/10 |
| 16 | 0.1173 → 0.1191 (+1.6%) | 0.0479 → 0.0459 (−4.3%) | | 2/10 |

By order after pass 1, new over old: 1.15, 1.32, 1.13, 0.87, 0.72, 1.45, 1.29, 0.60, 1.02, 0.43. The four orders that
improve, improve by more than the six that worsen.

Why an order's number moves at all: abalone's features are nearly collinear (the correlation matrix's eigenvalues
run from 0.0067 to 6.6), so the excess after a pass is the unfinished convergence along the slow directions from
wherever the first few dozen rows left the fit. The cap changes those rows: at `lr_n = 0.5 / sqrt(1 + n)` the gain
`lr_n (1 + |z|²)` passes 1 on 32 to 43 rows of the first pass and passes 2 on 7 to 14 of them, over the ten orders
(counted with `z` at the whole set's moments, an approximation of the running scaler's). Those 7 to 14 are the steps
M6-1 exists for. One outlier row keeps a gain of 3.9, 2.9 and 2.4 in passes 2 to 4; uncapped, 2.0.0 took a
residual-expanding step on it every pass.

The `[[raised]]` reason's "each pass's excess loss reads about 13% higher, falling at the same rate" is the worst
order's reading only. The worst order's excess share does fall: 14.6, 13.2, 11.4, 9.9, ..., 1.6% at pass 16.

---

## S3. `sgd` 0.9 quantile, `inv_scaling`, no decay: the worst seed at 1,000 and 10,000 rows (2 numbers)

**Sign off.** Reason text for the two `[[signoff]]` entries:

> the worst seed alone moved: at 1,000 rows seed 13 reads 0.0387 where it read 0.0305, while seed 3, 2.0.0's worst, fell from 0.0307 to 0.0278; over the 50 seeds the mean excess is 1.3% lower (paired standard error 4.8%), the p95 6.6% lower, the median ratio 0.93, and 21 seeds read higher. At 10,000 rows seed 24 reads 11% higher, the mean 0.5% higher (1.7%), the p95 7.9% lower, 24 seeds higher; at 100,000 rows the worst is 3.7% higher and the mean 1.9% lower. The quantile step is a sign times the rate and is not capped; the warm-up's switch and the level's step change every seed's first rows, and no part of the distribution moved against the fit

### Evidence (`cmp_q09.out`)

| rows | worst (seed) | p95 | median | mean | per-seed new/old: median; geometric mean; higher |
|---|---|---|---|---|---|
| 1,000 | 0.030729 (3) → 0.038734 (13) | 0.02979 → 0.02782 | 0.004251 → 0.004254 | 0.007966 → 0.007859 | 0.930; 0.964; 21/50 |
| 10,000 | 0.001467 (24) → 0.001635 (24) | 0.001237 → 0.001139 | 0.000523 → 0.000508 | 0.000590 → 0.000593 | 0.998; 0.987; 24/50 |
| 100,000 | 0.000491 (5) → 0.000509 (5) | 0.000352 → 0.000341 | 0.0001605 → 0.0001605 | 0.000188 → 0.000184 | 0.992; 0.973; 23/50 |

The top five seeds at 1,000 rows are the same five on both builds (3, 13, 18, 5, 23) in a different order. The
intercept's mean signed distance to QuantReg's at 1,000 rows fell from +0.142 to +0.112.

Later rows: the worst seed's excess share is +26%, +11%, +3.7% at 1,000, 10,000 and 100,000 rows, a transient in
that seed; the seeds' mean is −1.3%, +0.5%, −1.9%, no drift at any mark. The recorded reason's note that an 11-row
level rule read 0.108 and a 22-row one 0.052 on this build shows how far one seed's first rows move this number;
the rule that shipped leaves the distribution where 2.0.0 had it.

---

## S4. `sgd` median, level break at row 4,000, half-life 200: the p95 at 12 half-lives (1 number)

**Sign off.** Reason text for the `[[signoff]]` entry:

> a p95 of 50 seeds of a sign step's wander about the decayed fit, 2,400 rows past the break at a settled rate of 2 / 290: its sampling error is 9% of it (bootstrap of the seeds' values). The seeds' mean moved +2.0% with a paired standard error of 3.2%, the geometric mean ratio is 0.998, 26 of 50 seeds read higher, and the worst seed (14 on both) +6.5%. On 50 other streams of the same design the same p95 moved -12% (0.0408 to 0.0358) and the mean -3.5%. The first rows of each path differ, and two sign-step paths stay a fraction of a step apart for good, so each seed's value is redrawn within the same distribution

### Evidence (`cmp_break.out`, `cmp_break48.out`)

| streams | statistic at 12 half-lives | 1.6.0 build | cc-D build | move |
|---|---|---|---|---|
| the ledger's 50 | p95 (nearest rank) | 0.031926 | 0.036226 | +13.5% |
| | worst | 0.039729 | 0.042329 | +6.5% |
| | mean; median | 0.01984; 0.01938 | 0.02025; 0.01987 | +2.0%; +2.5% |
| 50 others, same design | p95 (nearest rank) | 0.04082 | 0.03582 | −12.3% |
| | worst | 0.05185 | 0.04982 | −3.9% |
| | mean | 0.02177 | 0.02101 | −3.5% |
| the ledger's 50, before the break (row 4,000) | mean; p95 (interpolated) | 0.02018; 0.0336 | 0.01942; 0.0360 | −3.8%; +7% |

This is not a transient and needs no wash-out argument: the fit sits in steady state on both builds (20 half-lives
before the break, 12 after), the transient at 1 to 6 half-lives past the break is the same on both to 2% in every
seed (to 9% at 8), and the per-seed values at 12 correlate at 0.84 with ratios from 0.22 to 2.29 either way. A nearest-rank p95
of 50 such values moves 9% from one draw of seeds to the next; +13.5% on one draw and −12.3% on another is that.
Nothing M6-3 or M6-9 did reaches row 6,400 except through which side of a tie each early step fell on.

---

## Follow-ups (test-only; neither gates a sign-off)

### K-1. Hold the noise estimate to filterpy's innovations, not to an unreachable quantile

`tests/test_second_opinion_grids.py`, in `test_each_targets_se_is_its_own_filters_over_fifty_seeds`. In the filterpy
loop, after each `kf.update`, keep `c_i = float(kf.y)**2 * r / float(kf.S)` (filterpy's residual and innovation
variance; `e²/s` in units of the noise times `r`). Form its EW mean at the spec's half-life, a row counting once:
`m_i = (λ W_{i-1} m_{i-1} + c_i) / (λ W_{i-1} + 1)`, `W_i = λ W_{i-1} + 1`, `λ = 2^(-1/500)` (Polars'
`ewm_mean(half_life=500, adjust=True)` is the same number). Record per seed

```
y{j}_se_over_innovation_estimate = max over rows >= 2000 and the three coefficients of
    | se_bank / (se_filterpy * sqrt(m / r)) - 1 |          ideal 0
```

Expected on cc-D (darwin-arm64, 50 seeds): worst 1.22e-3 for y0 and 4.4e-5 for y1 (3.0e-4 and 1.1e-5 from row
3,000). On the 1.6.0 build the same case reads 2.5e-2 on both targets, so it separates the old estimate from the new
by a factor of 20 to 570, where the quantile cases separate them by less than their own sampling spread. Bound the
test at 5e-3. The existing six cases and their four signed-off numbers do not move. If the q01/q99 cases are kept,
their honest ideals are 0.969 and 1.032 (a `[[raised]]` `.ideal` entry each); I would leave them as they are and let
K-1 carry the claim.

### W-1. In the wild cell, record the gap to the truth beside the gap to the contaminated fit

`tests/test_convergence.py`, `test_front_loaded_adversity`, in the `np.isinf(half_life) and key in ("sgd:squared",
"pa")` branch: also record `p.to_truth[c].values` as `{kind}_inf_truth_at_{cut}` for both cuts (the pattern
`start_inf_truth_at_2000` already uses; `front_loaded` computes `to_truth` and discards it). Correct the comment
above `ADVERSE["sgd:squared"]`: the `1/n` it cites from 2,000 rows is mostly the oracle's own `3e4 / n`.

Expected on cc-D for `sgd:squared`, `wild`: at 2,000 rows worst 25.6 (seed 3), p95 about 15.7, median 4.23; at 8,000
worst 6.80, p95 about 3.84, median 1.07. This is a clearer number, not a quieter one: against 2.0.0 its worst seed
would also have read +43% (17.8 → 25.6) with the median 19% lower. It would not have spared this sign-off.

### An observation, no spec

All 11 sgd numbers are a worst of 50, a worst of 10, or a p95 of 50, of quantities set by a path's first rows. Any
change that perturbs the first rows redraws them: per-seed ratios here run 0.2 to 2.3 with medians of 0.93 to 1.02.
The release check will ask for these sign-offs again after the next such change, whatever it is. The seeds' mean
with its paired standard error (in `summary_all.out` and the sections above) is the statistic that told a redraw
from a regression in each of the five groups.

## Reproduce

```
D=.claude/coord/584/drift-evidence        # from /Users/hgilde/dev/polars-online
uv run --no-sync python -I $D/sgd_cases.py $D wild,break,q09,abalone,wild128k,break48     # 1.6.0 build -> old-*.json
.claude/slots/2/.venv/bin/python -I $D/sgd_cases.py $D wild,break,q09,abalone,wild128k,break48   # cc-D -> new-*.json
cd $D && for s in summary_all cmp_wild wild_seeds cmp_abalone abalone_cap_rows cmp_q09 cmp_break; do uv run --no-sync python -I $s.py; done
uv run --no-sync python -I cmp_wild.py wild128k; uv run --no-sync python -I cmp_break.py break_level48
/Users/hgilde/dev/polars-online/.claude/slots/2/.venv/bin/python -I kalman_ratio.py 50     # cc-D
uv run --no-sync python -I kalman_ratio_anybuild.py 50                                       # 1.6.0 build (from the main checkout)
uv run --no-sync python -I kalman_q01_theory.py
```

Limits: everything was run on darwin-arm64; the ledger holds linux-x86_64's numbers, which these runs match to the
printed digits for all 15, on both builds. The old build is the
1.6.0 extension, taken as v2.0.0's arithmetic on the strength of reproducing v2.0.0's ledger, not of a build at the
tag. S2's attribution to the cap rests on the capped-row count and on AdaGrad not moving; it was not reverted alone.
