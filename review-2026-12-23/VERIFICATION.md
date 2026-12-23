<!-- kind: record -->
# Review of 2026-12-23: the second run and the lead's checks

Two checks made after the areas filed their findings and before anything went in these records. The summary is in [README.md](README.md).

## The second run

Four further reviewers, none of whom had written the findings they took, each tested about a dozen of the 50 findings that matter most. Each wrote scripts of its own, on its own streams and seeds, without the area's scripts; ran them under the newest build and, for "since", under the 2.2.0 build or an older one; varied the case at least once; and compared with an independent reference where one exists. Each entry gives the claim tested, the run, a variation, the mechanism as far as it was read, a view on the severity, and a note where the entry as filed needs a correction. "I" in an entry is that reviewer.

All 50 reproduced: 45 as filed, 4 smaller than filed and 1 larger. The corrections of size, threshold and date are carried into the lead's note under each finding.

| Finding | Verdict | Where it is | Counted |
|---|---|---|---|
| [SLV-01](#v-slv-01) | confirmed | [entry](MODELS.md#slv-01) | High |
| [SLV-02](#v-slv-02) | confirmed, smaller | [entry](MODELS.md#slv-02) | High |
| [ROB-02](#v-rob-02) | confirmed | [entry](MODELS.md#rob-02) | High |
| [ROB-01](#v-rob-01) | confirmed | [entry](MODELS.md#rob-01) | High |
| [DEC-02](#v-dec-02) | confirmed | [entry](CROSS-CUTTING.md#dec-02) | Medium |
| [FLT-01](#v-flt-01) | confirmed | [entry](MODELS.md#flt-01) | High |
| [FLT-02](#v-flt-02) | confirmed | [entry](MODELS.md#flt-02) | High |
| [GLX-01](#v-glx-01) | confirmed | [entry](MODELS.md#glx-01) | High |
| [ARC-07](#v-arc-07) | confirmed | [entry](CROSS-CUTTING.md#arc-07) | Medium |
| [SLV-08](#v-slv-08) | confirmed | [entry](MODELS.md#slv-08) | Medium |
| [GRA-01](#v-gra-01) | confirmed | [entry](MODELS.md#gra-01) | High |
| [GRA-02](#v-gra-02) | confirmed | [entry](MODELS.md#gra-02) | High |
| [GRA-05](#v-gra-05) | confirmed | [entry](MODELS.md#gra-05) | High |
| [GRA-04](#v-gra-04) | confirmed | [entry](MODELS.md#gra-04) | High |
| [TST-01](#v-tst-01) | confirmed | [entry](CROSS-CUTTING.md#tst-01) | Medium |
| [CLS-01](#v-cls-01) | confirmed | [entry](MODELS.md#cls-01) | High |
| [CLS-02](#v-cls-02) | confirmed, smaller | [entry](MODELS.md#cls-02) | High |
| [CLS-03](#v-cls-03) | confirmed | [entry](MODELS.md#cls-03) | Medium |
| [FRS-01](#v-frs-01) | confirmed | [entry](MODELS.md#frs-01) | High |
| [FRS-02](#v-frs-02) | confirmed | [entry](MODELS.md#frs-02) | High |
| [FRS-05](#v-frs-05) | confirmed | [entry](MODELS.md#frs-05) | Medium |
| [FRS-08](#v-frs-08) | confirmed, smaller | [entry](MODELS.md#frs-08) | Medium |
| [GAR-02](#v-gar-02) | confirmed | [entry](MODELS.md#gar-02) | High |
| [GAR-01](#v-gar-01) | confirmed | [entry](MODELS.md#gar-01) | High |
| [GAR-03](#v-gar-03) | confirmed | [entry](MODELS.md#gar-03) | High |
| [GAR-04](#v-gar-04) | confirmed | [entry](MODELS.md#gar-04) | High |
| [GAR-05](#v-gar-05) | confirmed | [entry](MODELS.md#gar-05) | High |
| [DEC-04](#v-dec-04) | confirmed | DEC-04 (counted under [GAR-05](MODELS.md#gar-05)) | - |
| [ARM-02](#v-arm-02) | confirmed | [entry](MODELS.md#arm-02) | High |
| [ARM-03](#v-arm-03) | confirmed, smaller | [entry](MODELS.md#arm-03) | High |
| [ARM-01](#v-arm-01) | confirmed | [entry](MODELS.md#arm-01) | High |
| [SKT-01](#v-skt-01) | confirmed | [entry](MODELS.md#skt-01) | High |
| [MOM-01](#v-mom-01) | confirmed | [entry](MODELS.md#mom-01) | High |
| [CHG-01](#v-chg-01) | confirmed | [entry](MODELS.md#chg-01) | High |
| [CHG-02](#v-chg-02) | confirmed, larger | [entry](MODELS.md#chg-02) | High |
| [INF-01](#v-inf-01) | confirmed | [entry](MODELS.md#inf-01) | High |
| [INF-04](#v-inf-04) | confirmed | [entry](MODELS.md#inf-04) | Medium |
| [INF-02](#v-inf-02) | confirmed | [entry](MODELS.md#inf-02) | Medium |
| [INF-03](#v-inf-03) | confirmed | [entry](MODELS.md#inf-03) | Medium |
| [SKT-02](#v-skt-02) | confirmed | [entry](MODELS.md#skt-02) | High |
| [SKT-04](#v-skt-04) | confirmed | [entry](MODELS.md#skt-04) | Medium |
| [SKT-06](#v-skt-06) | confirmed | [entry](MODELS.md#skt-06) | Low |
| [STA-06](#v-sta-06) | confirmed | [entry](CROSS-CUTTING.md#sta-06) | Medium |
| [STA-02](#v-sta-02) | confirmed | [entry](CROSS-CUTTING.md#sta-02) | Medium |
| [MOM-03](#v-mom-03) | confirmed | [entry](MODELS.md#mom-03) | Medium |
| [GLX-02](#v-glx-02) | confirmed | [entry](MODELS.md#glx-02) | Medium |
| [SPD-01](#v-spd-01) | confirmed | [entry](CROSS-CUTTING.md#spd-01) | Medium |
| [GLX-04](#v-glx-04) | confirmed | GLX-04 (counted under [SPD-01](CROSS-CUTTING.md#spd-01)) | - |
| [SPD-02](#v-spd-02) | confirmed | [entry](CROSS-CUTTING.md#spd-02) | Medium |
| [HFQ-01](#v-hfq-01) | confirmed | [entry](MODELS.md#hfq-01) | Medium |

### Part 1

<a id="v-slv-01"></a>
#### SLV-01: confirmed

- **Claim tested:** `rls` at its default `delta = 1` shrinks slopes of small-unit features to nothing, predicts a target with a level `c / (n + 1)` low and gives up a feature fed as a level, serving the result without a notice.
- **My run:** `slv01.py`, newest build and the build of 2026-12-11; 20,000 rows, two unit drivers (true slopes 0.8, -0.4), seeds 101, 202, 303, noise sd 0.05 and 0.5, `half_life = inf` and 500; root mean square of `pred - y` in noise sds over rows 20-100 / 100-1,000 / 1,000-5,000 / 5,000-20,000. References: `ewridge` at its defaults and my own numpy recursive least squares (prior `delta I`, intercept included). At noise 0.05, no decay: centred target 1.06 / 1.02 / 0.99 / 1.00; target plus 100: 47.8 / 6.50 / 1.33 / 1.02; a feature fed as `4 + 0.05 z`: 16.7 / 14.9 / 11.4 / 6.2; features at `1e-4 z`: 18.7 / 17.7 / 18.0 / 17.9. `ewridge` reads 0.98 / 1.02 / 0.99 / 1.00 on every one. The library equals my numpy recursion with `delta = 1` to the digits printed in all seven cases, so this is the estimator the documentation states and not a slip of arithmetic. At `1e-4` units the fitted slope times the scale is 0.00016 against 0.8; the closed form `n s^2 / (n s^2 + 1)` gives 0.0002 of the truth. Served share 0.9997, no warning in any run. `delta = 1e-9` or `1e-12` restores 0.96 / 0.97 / 1.01 / 1.00. The build of 2026-12-11 gives the same `rls` numbers.
- **Variation:** target plus 30 (14.4 / 2.17 / 1.03 / 1.00, the `c / (n + 1)` law); a feature `50 + z` (16.4 / 13.3 / 7.9 / 3.2); features at `1e-2` (18.6 / 16.8 / 14.0 / 8.5); `half_life = 500` (the `1e-4` case still 17.9 in rows 1,000-5,000 and 7.9 in rows 5,000-20,000; the level target is back to 1.03 by rows 1,000-5,000). With noise comparable to the signal (sd 0.5 against a signal sd of 0.89) the multiples are much smaller because the yardstick is larger: plus 100 reads 4.8 / 1.19 / 1.00 / 1.00, the level feature 1.95 / 1.79 / 1.50 / 1.17, the `1e-4` features 2.14 / 2.03 / 2.05 / 2.05, which is the error of predicting the mean (all signal lost).
- **Mechanism:** read `crates/rheon-core/src/rls.rs:1-47` and the `delta` paragraph of the builder's docstring: `A_0 = delta m I`, intercept penalised, unit "the features' squared, summed", default 1.0. Matches the entry.
- **Severity:** High, as filed. A default loses the whole signal on return-unit features for the whole stream without decay, silently.
- **Note:** the entry's "4 to 48 noise standard deviations" comes from a stream with noise 0.05 against a signal near 1 (R squared about 0.997); the error is the lost signal or the lost level, so in noise sds it scales with the signal-to-noise ratio. On noisier data the level-target case is short-lived (under 1.2 after 100 rows at noise 0.5); the small-unit-feature case is the one that stays categorical on any data. My figures for the level-feature and `1e-4` cases are larger than the entry's (16.7 and 18.7 against 10.6 and 11.2) only because my slopes differ. The builder's docstring does state the unit, so this is a default that is documented and unsuited, not an undocumented behaviour. In the build of 2026-12-11 `ewridge` at its defaults showed the same loss at `1e-4` units (18.5 / 17.5 / 17.8 / 17.7), which the later repair removed; `rls` is what was left.

<a id="v-slv-02"></a>
#### SLV-02: confirmed, smaller

- **Claim tested:** at the default `max_iter = 100`, every `lasso` path point but the first stops short of the lasso solution on correlated features at every solve, leaving coefficients several standard errors off and a worse out-of-sample error, with only a counter to show it.
- **My run:** `slv02.py` and `slv02b.py`, newest build; equicorrelated blocks of 20 and 50 features at 0.5, 0.7 and 0.9 (and a two-factor design), unit noise, penalties `[0.3, 0.1, 0.03, 0.01]` (to 0.003 for the out-of-sample runs), everything else default; four kinds of true slopes, two or more seeds each. Reference: scikit-learn `Lasso` (`tol = 1e-13`) on the same rows standardized by their own mean and sd, the stationarity conditions computed in numpy, and the library itself at `max_iter = 100000` (which equals scikit-learn to 2e-9 at every penalty in every run: the estimator is right). Largest slope gap at the end of 3,000 undecayed rows, in ordinary-least-squares standard errors of the slope:

  | true slopes | 20 features, 0.9 | 20, 0.7 | 50, 0.7 |
  |---|---|---|---|
  | a ramp from +1 to -1 across the block | 3.2 and 2.7 (penalty 0.03), stationarity missed by 0.035 against a penalty of 0.03, support 14 against 15 | 0.32 | 4.8 to 6.0 at 0.1, 0.03 and 0.01, support differs |
  | every slope nonzero, random signs, sd 0.4 | 0.66 and 0.93 (penalty 0.01) | 0.03 to 0.16 | 0.94 and 0.32 |
  | every slope nonzero, one sign | 0.26 | 0.06 | 0.27 |
  | a quarter of the slopes nonzero | 0.03, 0.04 (and 0.04, 0.02, 0.11 in `slv02.py`) | 0.00 | 0.06, 0.10 |

  Out-of-sample mean squared error over the second half of 6,000 rows, default against converged: ramp, 50 features at 0.7, half-life 500: 1.678 against 1.190 at penalty 0.03, 1.236 against 1.057 at 0.01, 1.108 against 1.042 at the selected 0.003; ramp, 20 at 0.9: 1.149 against 1.176 at 0.03 (the unconverged fit scores better there), selection differs on 43% of rows; random-sign dense, 50 at 0.7: 1.168 against 1.119 and 1.016 against 0.996 on one seed, 1.158 against 1.157 on the other; one-sign dense and sparse truths: equal to three or four digits. No warning in any run; `solve_failures` is in the thousands in every run, including those that agree with the reference to nine digits.
- **Variation:** the sparse and one-sign truths, the two-factor design (30 features, 0.8: 2e-7 at worst), correlation 0.5 (1e-10). The size of the miss is set by where the signal lies, not by the correlation alone: it is large when the slopes oppose each other inside a correlated block (signal in the low-variance directions), moderate on mixed-sign dense slopes, and absent when the support is small or the slopes share a sign. The 2.2.0 build gives the output of `slv02b.py` to the digit, timings aside.
- **Mechanism:** read `crates/rheon-core/src/lasso.rs:1372-1407`: the start vector is `prev[j][0]`, the previous solve's solution at the first (largest) penalty, and the loop over the path then carries `b` from one penalty to the next within the solve; `self.beta` holds every path point's last solution and only index 0 is read. Matches the entry. The converged runs cost 2 to 30 times the default per row in my runs, as the entry says.
- **Severity:** High on the scale's letter (0.2 to 0.9 standard errors on an ordinary dense design at the defaults, silently; several on a spread-type signal), but I would call it the low end of High, or Medium-to-High: the several-standard-error figures and the error ratios of 1.4 need the ramp truth.
- **Note:** the entry's title and severity line read as if pairwise correlation of 0.7 to 0.9 were enough. It is not: with a quarter of 20 or 50 slopes nonzero, or all of one sign, the default fit agrees with the reference to 0.1 of a standard error or better and the out-of-sample error is the same to three or four digits. The entry's figures come from the canonical generator's slopes, which run from +1 to -1 across the block; that is a legitimate case (a long-short spread on correlated signals) but it is the unfavourable one, and the entry should say so. What holds everywhere is the second half of the claim: the counter rises on every solve whether the miss is 1e-10 or the size of the penalty, so it cannot tell the user which case they are in.

<a id="v-rob-02"></a>
#### ROB-02: confirmed

- **Claim tested:** a default `quantile` serves the conditional mean on its first rows and stays well inside its level until the refit at row 500, so that in a group's first 500 rows a 0.99 line is breached 5% to 14% of the time.
- **My run:** `rob02.py`, newest build and the 2.2.0 build; 400 groups of 700 rows through one bank with `group=`, `y = 2 + x beta + e`, (a) normal noise and two features, (b) `t(4)` noise scaled to unit variance and four features; `half_life = inf`, everything else default; share of served rows with `y < pred` by row index. Reference: my own linear programme for the exact quantile regression of a group's rows before row `i`, scored on row `i` (300 groups; 120 at rows 400 and 600). Newest build, normal noise:

  | rows | 3-7 | 8-19 | 20-39 | 40-79 | 80-159 | 160-319 | 320-499 | 500-699 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 0.99, default | 0.497 | 0.627 | 0.793 | 0.868 | 0.913 | 0.941 | 0.954 | 0.988 |
  | 0.99, `quantile_refit_rows=30` | 0.497 | 0.627 | 0.867 | 0.968 | 0.975 | 0.980 | 0.983 | 0.985 |
  | 0.99, exact fit at row | (10) 0.757 | | (30) 0.920 | (60) 0.963 | (120) 0.970 | (240) 0.980 | (400) 0.983 | (600) 0.983 |
  | 0.9, default | 0.497 | 0.606 | 0.750 | 0.810 | 0.847 | 0.869 | 0.880 | 0.899 |
  | 0.05, default | 0.497 | 0.358 | 0.227 | 0.150 | 0.117 | 0.089 | 0.077 | 0.051 |
  | 0.05, exact fit at row | (10) 0.230 | | (30) 0.103 | (60) 0.067 | (120) 0.050 | (240) 0.037 | (400) 0.033 | (600) 0.067 |
  | 0.5, default | 0.497 | 0.491 | 0.503 | 0.495 | 0.501 | 0.498 | 0.499 | 0.501 |

  The exact fit's binomial standard error is 0.010 to 0.016 at 0.99 and rows 30 to 240. At 0.99 and rows 80 to 159 the default is breached on 8.7% of rows against 3.0% for the exact fit at row 120 (5.7 of its standard errors) and 2.5% with a refit at 30 rows; at rows 160 to 319, 5.9% against 2.0%. Served share 0.9957, first served row 3, no warning, and `withheld_reason` holds `below_min_weight` only.
- **Variation:** `t(4)` noise, four features: 0.99 default reads 0.830 / 0.890 / 0.922 / 0.937 over rows 40-79 / 80-159 / 160-319 / 320-499 and 0.985 after, exact fit 0.950 at row 60 and 0.973 at row 120; the 0.05 line is breached on 13.4%, 10.3% and 8.6% of rows 80 to 499. `half_life = 100` reads 0.883 / 0.929 / 0.961 / 0.975 at the 0.99 level over the same bands: a little better than no decay, still short. The 2.2.0 build shows the same shape (0.99 default: 0.867 / 0.905 / 0.933 / 0.948, then 0.993).
- **Mechanism:** read `crates/rheon-core/src/huber_refit.rs:140-160` (`DEFAULT_REFIT_ROWS = 500`), `crates/rheon-polars/src/stream/model_cfgs.rs:2118-2141` (`quantile` is the one kind kept at the fixed count, for the recorded last-place reason) and `crates/rheon-core/src/robust.rs:2407-2413` (the row taken as `Fit { w: weight, target: yj }` while the fit does not lean). Matches the entry.
- **Severity:** High, as filed. A default, clean data, a tail line breached several times as often as asked for hundreds of rows of every group, with no reason given.
- **Note:** the entry's headline range (5% to 14%) spans both of its streams; on the plain normal stream the 0.99 figure over rows 80 to 499 is 4.6% to 8.7%. The first band (rows 3 to 7 at 0.49) is the least-squares warm-up and is the same thing [DEC-02](CROSS-CUTTING.md#dec-02) reports for the median. The exact fit itself under-covers at small counts (0.92 at 30 rows), so part of the early shortfall is not the library's; the comparison that counts is against the exact fit, and it holds.

<a id="v-rob-01"></a>
#### ROB-01: confirmed

- **Claim tested:** in the newest build only, a tail `quantile` under a half-life of 50 to 250 rows sits inside its level: a 0.99 line is breached 2 to 4 times as often as asked and about twice as often as the exact decayed fit, where the build of 2026-12-13 over-covered slightly.
- **My run:** `rob01.py`, newest build and the build of 2026-12-13; 30 streams of 4,000 rows as groups, `y = 0.5 + 0.7 x1 - 1.2 x2 + e` (ten features in one cell), default `rp.spec.quantile(..., half_life=hl)`; share of rows after row 1,000 with `y < pred`. Reference: my own linear programme for the minimiser of the exponentially weighted check loss over the last ten half-lives before a random checkpoint, scored on the checkpoint's row (3,000 checkpoints at a half-life of 50 from three draws, 600 at 100).

  | noise, features, level, half-life | newest build | build of 2026-12-13 | exact decayed fit (binomial se) |
  |---|---:|---:|---:|
  | normal, 2, 0.99, 50 | 0.9676 | 0.9910 | 0.9797 (0.0026) |
  | normal, 2, 0.99, 100 | 0.9784 | 0.9912 | 0.9883 (0.0044) |
  | normal, 2, 0.99, 250 | 0.9856 | 0.9926 | not run |
  | normal, 2, 0.01, 100 | 0.0226 | 0.0090 | 0.0233 (0.0062) |
  | normal, 2, 0.975, 75 | 0.9633 | 0.9774 | not run |
  | `t(3)`, 2, 0.99, 50 | 0.9545 | 0.9793 | 0.9787 (0.0026) |
  | `t(3)`, 2, 0.99, 100 | 0.9694 | 0.9831 | not run |
  | `t(3)`, 2, 0.95, 100 | 0.9373 | 0.9472 | not run |
  | normal, 10, 0.99, 100 | 0.9574 | 0.9950 | not run |
  | normal, 2, 0.95, 100 | 0.9426 | 0.9511 | not run |
  | normal, 2, 0.9, 50 | 0.8896 | 0.9007 | 0.8890 (0.0099) |

  The library's standard error over streams is 0.0002 to 0.0009. Breach at the 0.99 level in the newest build: 3.2%, 2.2% and 1.4% on normal noise at half-lives 50, 100 and 250, 4.6% and 3.1% on `t(3)`, 4.3% at ten features: 1.4 to 4.6 times the 1% asked, as the entry says. Against the exact decayed fit: 3.2% against 2.0% at normal, 50 (4.7 of the reference's standard errors); 2.2% against 1.2% at normal, 100 (2.3); 4.6% against 2.1% at `t(3)`, 50 (9.2). At the 0.01 level and a half-life of 100 my reference reads 0.0233 with a standard error of 0.0062, the library 0.0226: no difference shown, and none excluded. At 0.9 there is none, as the entry says.
- **Variation:** the 0.975 level at a half-life of 75 (3.7% breached for 2.5% asked; the earlier build 2.3%); the low tail; ten features. The change between the two builds is the firm part of the result and is far outside any error: every tail cell moved from at or above its level to below it.
- **Mechanism:** read `crates/rheon-core/src/robust.rs:4468-4489` (`leans`: `warm_done && aged_rows >= k`) and `:2407-2413` (the row taken as an ordinary least-squares row, weight `w`, target `y`, when the fit does not lean). The code is as the entry describes. I did not rerun the entry's attribution (the emulation with one rule changed at a time), so that the fallback row, and not the narrower band alone, carries most of the gap is not verified here.
- **Severity:** High, as filed, for the newest build: a rolling tail line at its defaults is breached two to four times as often as asked, and the change arrived silently between two builds. Against the exact decayed estimator the excess is 1.6 to 2.1 times, which alone would be Medium.
- **Note:** "about twice as often as the exact decayed fit" holds for `t(3)` noise (2.1 times) and for normal noise at a half-life of 100 (1.9 times); at normal noise and a half-life of 50 I get 1.6 times, and at the 0.01 level my reference (600 checkpoints) is too coarse to show a difference either way. A large part of the shortfall against the level asked belongs to any estimator with so short a memory (the exact fit is breached on 2.0% of rows for 1% asked at a half-life of 50), which the entry says; a reader of the title alone would not know it. No release carries the change.

<a id="v-dec-02"></a>
#### DEC-02: confirmed

- **Claim tested:** `huber`, `quantile`, `expectile`, `lasso` and `sgd` serve from one row per unknown and their first served predictions are 1.4 to 3.8 noise standard deviations from the true mean, worse than the target's running mean, where `ewridge` and `rls` wait and serve about 0.9.
- **My run:** `dec02.py`, newest build and the build of 2026-12-13; 300 groups of 80 rows through one bank with `group=`, five standard-normal features with slopes drawn from uniform(-1, 1), intercept -0.4, unit noise, `half_life = 200` and nothing else set; root mean square of `pred - true mean` in noise sds. References: the running mean of the target, and numpy least squares on the rows before the row.

  | model | first served row | error at the first served row (rms; 95th percentile) | rows 7-9 | rows 10-14 | rows 15-29 | all served rows | share served |
  |---|---|---|---|---|---|---|---|
  | `ewridge` | 14 | 1.03; 2.03 | withheld | 1.03 (20% served) | 0.67 | 0.473 | 0.825 |
  | `rls` | 12-13 | 0.89; 1.64 | withheld | 0.86 (46%) | 0.63 | 0.461 | 0.841 |
  | `kalman(coef_half_life=200)` | 14 | 1.00; 1.97 | withheld | 1.00 (20%) | 0.68 | 0.476 | 0.825 |
  | `huber` | 7 | 5.92; 9.09 | 3.80 | 1.18 | 0.72 | 0.946 | 0.912 |
  | `quantile(0.5)` | 7 | 5.92; 9.09 | 3.73 | 1.16 | 0.71 | 0.943 | 0.912 |
  | `expectile(0.5)` | 7 | 5.90; 9.09 | 3.72 | 1.16 | 0.67 | 0.922 | 0.912 |
  | `lasso(penalties=[0.01])` | 7 | 2.73; 5.02 | 2.10 | 1.13 | 0.67 | 0.675 | 0.912 |
  | `sgd` | 7 | 1.51; 3.02 | 1.45 | 1.14 | 0.88 | 0.709 | 0.912 |
  | running mean of the target | | | 2.00 | 2.02 | 1.96 | | |
  | numpy least squares | | 5.31 at row 7 | 3.41 | 1.20 | 0.68 | | |

  The three robust models equal plain least squares on their first rows (my numpy fit reads 5.31 at row 7 on half the groups against their 5.92 on all), which is the claim's mechanism seen from outside.
- **Variation:** noise sd 3 (signal sd about 1.3): the same models read 2.70 to 2.71 on rows 7 to 9, where the running mean reads 0.66 and `ewridge` withholds; three features (first served row 5, robust models 4.2 to 4.4 on rows 5 to 7, running mean 1.55); ten features, 200 groups of 100 rows (first served row 12, 5.3 to 5.4 on rows 12 to 14, running mean 1.68, `lasso` 2.02, `sgd` 1.29).
- **Mechanism:** read the default-floor function at `crates/rheon-polars/src/spec/decay_defaults.rs:179` and the paragraph of `docs/explanation/warm-up-and-readiness.md` that names which models have the noise gate ("every linear model except `ewridge`, `rls`, a linear-Gaussian `kalman` and `holt` defaults `min_weight` to one row per parameter"). Matches.
- **Severity:** Medium; I would move it down from High. The output is categorically poor (worse than no model) and silent, but its reach is the first `k + 2` to about `2k + 5` rows of a group, 3 to 8 rows at five features, and by row 15 all models agree. It is High only for a user with very many short groups.
- **Note:** the root mean square at the first served row is not a stable number: with `p + 1` rows for `p` unknowns the least-squares prediction error has no finite variance, so the figure depends on the seeds (3.77 in the entry, 5.9 here, 6.9 at three features and 8.4 at ten); the 95th percentile (8.5 to 9.1) is the steadier measure and agrees with the entry's 8.54. `sgd` is the mild case: at noise sd 3 it reads 0.88 on its first rows, on a par with the gated models and not worse than they are, and it beats the running mean only when the signal is strong; I would not list it with the other four. Under the build of 2026-12-13 the five models read the same to the digits printed, and `rls` and `kalman` then served from row 7 at 1.12 and 1.94, so the gate's arrival in those two is visible and the other five are as they were.

<a id="v-flt-01"></a>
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

<a id="v-flt-02"></a>
#### FLT-02: confirmed

- **Claim tested:** in the newest build a linear-Gaussian `kalman` at its defaults withholds every row when `coef_half_life` is at or below about `0.35 (2 k_total + 1)` rows, where 2.2.0 served 99.9%, and on fast drift the half-lives withheld are the accurate ones.
- **My run:** `flt02.py`, newest build and the 2.2.0 build; 12,000 rows, standard-normal features, every coefficient a random walk, unit noise, `half_life = 1000`, everything else default. References: the closed form for Kish's size of a full exponential memory, `(1 + lambda)/(1 - lambda)`, against `2 k_total + 1`; and my own numpy Kalman filter with the true `q` and `r` as the floor on the error. "Gate off" is `max_error_inflation = inf, min_weight = 0`.

  | features, drift sd a row | `coef_half_life` | Kish's size against `2 k_total + 1` | served, newest build | served, 2.2.0 | rmse with the gate off | true-parameter filter |
  |---|---|---|---|---|---|---|
  | 20, 0.05 | 10 | 28.9 / 43 | 0.0000 | 0.9982 | 1.691 | 1.578 |
  | 20, 0.05 | 14 | 40.4 / 43 | 0.0000 | 0.9982 | 1.630 | |
  | 20, 0.05 | 15 | 43.3 / 43 | 0.9953 | 0.9982 | 1.624 | |
  | 20, 0.05 | 20 | 57.7 / 43 | 0.9961 | 0.9982 | 1.620 | |
  | 20, 0.3 | 3 | 8.7 / 43 | 0.0000 | 0.9982 | 5.585 | 5.310 |
  | 20, 0.3 | 5 | 14.5 / 43 | 0.0000 | 0.9982 | 5.596 | |
  | 20, 0.3 | 14 | 40.4 / 43 | 0.0000 | 0.9982 | 6.160 | |
  | 20, 0.3 | 20 | 57.7 / 43 | 0.9960 | 0.9982 | 6.646 | |
  | 20, 0.3 | 30 | 86.6 / 43 | 0.9962 | 0.9982 | 7.473 | |
  | 10, 0.5 | 3 | 8.7 / 23 | 0.0000 | 0.9990 | 4.873 | 4.567 |
  | 10, 0.5 | 7 | 20.2 / 23 | 0.0000 | 0.9990 | 5.239 | |
  | 10, 0.5 | 8 | 23.1 / 23 | 0.9972 | 0.9990 | 5.359 | |
  | 10, 0.5 | 30 | 86.6 / 23 | 0.9980 | 0.9990 | 8.084 | |

  The cliff falls exactly where the closed form puts it (between 14 and 15 rows at 20 features, between 7 and 8 at 10). Every withheld row reads `above_max_error_inflation`; no warning is raised at build time or at run time. On the fast-drift streams the best withheld half-lives are within 5% to 7% of the true-parameter filter and the first one served is 10% to 19% worse than they are (17% to 25% above the true-parameter filter).
- **Variation:** five features, drift 0.1: `coef_half_life` 2, 3, 4 serve 12%, 8% and 18% of rows (not none), 5 serves 99.9%; three features: 2 and 3 serve 49% and 81%. So with few features the cliff is a slope: the count of determined coefficients moves from row to row and the gate opens on some rows. The served rows are no better than the withheld (1.459 against 1.456 over all rows at five features and a half-life of 2; 1.277 against 1.299 at three features), which agrees with the entry's remark that the gate does not sort rows by quality. On slow drift (20 features, 0.05) the withheld half-life of 10 is the worse fit (1.691 against 1.620 at 20), so "withholds the accurate fit" is the fast-drift case, as the entry's own table shows.
- **Mechanism:** read `crates/rheon-core/src/kalman/gate.rs:1-80`: the bound `sqrt(1 + e/(n_kish - e - 1))`, the default gate at `sqrt 2` withholding while `n_kish <= 2e + 1`, the sums aged by the filter's own retention, and the recorded reason for not using the filter's per-row variance (measured on a still truth). Matches the entry.
- **Severity:** High, as filed: a default returns an all-null stream for an ordinary setting of the model's main keyword, with no notice at build time, and it is a regression against the newest release. It is in no release yet.
- **Note:** nothing material to correct. The share served at the served half-lives is 0.995 to 0.998 in the newest build against 0.998 to 0.999 in 2.2.0, so the gate's cost away from the cliff is about 10 to 35 more rows withheld at the start.

<a id="v-glx-01"></a>
#### GLX-01: confirmed

- **Claim tested:** in the newest build a Poisson `glm` with no refit (`refit_rows=0`, or a group past the default `refit_budget`) under any finite half-life serves no row once every count is 17 or more, with the reason `below_min_weight`; 2.2.0 serves the same streams.
- **My run:** `glx01.py` and `glx01w.py`, newest build and the 2.2.0 build; 3,000 rows, three features of sd 0.3, mean count `exp(c)` for `c` in 1, 2.5, 3, 4, 5, 7, two seeds, regular rows; and a panel of 1,400 groups of 300 rows at the defaults. Reference: the same streams under 2.2.0, the same streams with the default refit, and the true mean (root mean square log error of the served rows).

  | mean count | smallest count | `refit_rows=0`, half-life 20 / 200 / 5,000 | `refit_rows=0`, no decay | default refit, half-life 200 | 2.2.0, `refit_rows=0`, half-life 200 |
  |---|---|---|---|---|---|
  | 3 | 0 | 0.997 served | 0.997 | 0.997 | 0.997 |
  | 12 | 1 | 0.998 | 0.998 | 0.998 | 0.998 |
  | 20 | 4 or 5 | 0.998 | 0.998 | 0.998 | 0.998 |
  | 55 | 19 or 23 | 0.000 at each half-life, both seeds | 0.998 | 0.998 | 0.998 |
  | 148 | 74 or 61 | 0.000 | 0.999 | 0.998 | 0.998 |
  | 1,097 | 555 or 566 | 0.000 | 0.999 | 0.998 | 0.998 |

  On the all-null streams `withheld_reason` is `below_min_weight` on 3,000 of 3,000 rows while `weight_sum` on the last row reads 29.4, 289.0 and 2,453.9; with `min_weight = 0` the reason becomes `not_identified` and still nothing is served. On the mean-148 stream the 2.2.0 build's served rows have a log error against the true mean of 0.004 to 0.021 over the three half-lives, so the fit being withheld is sound. Panel at the defaults (`half_life = 200`, no other keyword), mean count 403: groups 0 to 1,279 serve 0.983 of their rows, groups 1,280 to 1,399 serve 0.000 (120 groups); at mean count 7 every group serves 0.983; with 600 groups every group serves; under 2.2.0 all 1,400 groups serve 0.983.
- **Variation:** a first row of weight 3 before unit weights breaks the loop (0.997 served), as the entry says; half-lives from 20 to 5,000; two seeds. In my streams a mean of 55 never served because neither draw had a count under 17 in 3,000 rows; the entry's stream at that mean had one at row 29 and served from row 34. So the boundary is the stream's smallest count, as claimed, and a stream whose counts dip under 17 now and then recovers at the first such row.
- **Mechanism:** read `crates/rheon-core/src/glm/restart.rs:73-126`: `forgets` asks `held = lam * w_target` below the rows' own size and below the row's weight, and `started`; `started` returns `levels` for a target with no refit and `!r.over_budget || levels` for a finished one, and the comment beside it says in words that the first check is the hysteresis and that "a refit given up past the budget lifts nothing ... so there the start is the level's alone". Matches the entry. I did not read `level.rs` for the cut of 17; the runs place it between a smallest count of 5 and one of 19.
- **Severity:** High, as filed. The default configuration on a panel of more than 1,280 groups returns nothing for the later groups when counts are large, and the reason shown points at the wrong quantity. It is in no release.
- **Note:** on the single-stream runs the bank does raise one warning, that `min_weight` has not been met on any row for the last half-life (at half-lives 20 and 200; none at 5,000 within 3,000 rows); on the panel the only warning is the budget notice at group 1,280, which says the group keeps the one-pass fit. The entry mentions only the second.

<a id="v-arc-07"></a>
#### ARC-07: confirmed

- **Claim tested:** in `rls` and `krls` a row is learned for all targets or for none, so a target present on every row learns only where its sibling is present too, or is withheld until the sibling starts, while the default `weight_sum` counts every row.
- **My run:** `arc07.py`, newest build; 12,000 rows, four standard-normal features, two targets with their own slopes, unit noise, no decay, two seeds; `y` on every row, `y2` on every 25th row, on every 4th row, or null for the first 6,000 rows. Estimation error is the root mean square of `pred_y` minus the true mean over rows 2,000 on. Reference: the same target fitted alone by the same model, and the least-squares rate `sqrt((k + 1)/n)`.

  | kind | `y` alone | `y` beside `y2` on every 25th row | beside `y2` on every 4th row | `weight_sum` on the last row | rows 500 to 5,999 served when `y2` starts at row 6,000 |
  |---|---|---|---|---|---|
  | `rls` | 0.0293, 0.0369 | 0.1188, 0.1457 (4.0 times) | 0.0571, 0.0519 (1.4 to 2.0 times) | 11,999 | none (`above_max_error_inflation`); all when alone |
  | `krls` | 0.2054, 0.2524 | 0.4537, 0.4619 (1.8 to 2.2 times) | 0.2799, 0.3385 | 11,999 | none (`not_identified`); all when alone |
  | `ewridge` | 0.0294, 0.0368 | the same to four digits | the same | 11,999 | all |
  | `huber` | 0.0319, 0.0357 | the same | the same | 11,999 | all |

  No warning is raised in any run. The `rls` ratio is near `sqrt(25) = 5` and `sqrt(4) = 2`, the square root of the share of rows not learned, as the entry derives.
- **Variation:** the every-4th-row pattern (two horizons of a label sampled at different rates) and a second seed; `huber` as a second unaffected kind.
- **Mechanism:** read the `rls` docstring in `python/rheon/_spec.py` ("rows with any null target are predicted for all targets and learned for none because the factor `R` is shared") and the paragraph of the warm-up guide that says `rls` "learns only when all targets are present and checks its shared learned weight". The behaviour is stated in the documentation; the code path itself was not read. I did not look for the opt-in per-target weight column the entry mentions.
- **Severity:** Medium, as filed. It needs a two-target spec with unlike presence; the loss is then several-fold or total for the dense target and the default weight column gives no sign of it.
- **Note:** the behaviour is documented in the builder's docstring and in the guide, so this is a documented limit with a misleading default diagnostic and no notice at run time, and should be read as that, not as an undocumented defect. The entry's 5.4 for `rls` is 4.0 on my streams (the ratio depends on the band of rows averaged).

<a id="v-slv-08"></a>
#### SLV-08: confirmed

- **Claim tested:** in the newest build `ewridge`'s `se_coef` reads 0.4 to 0.8 of the coefficient's sampling sd through warm-up under lognormal weights of log-sd 1.5, where the build of 2026-12-13 over-read; against the other area's statement that under unequal weights it reads 0.99 to 1.12 from row 30 on and the under-read "was not reproduced".
- **My run:** `slv08.py`, newest build and the build of 2026-12-13; 500 streams per cell (as groups of one bank), unit noise independent of the weights, no decay, `emit_se_coef=True`, `coef_every=0`, everything else default; the mean over streams of `se_coef` over the standard deviation across streams of the same coefficient, averaged over the slopes (the spread over slopes is about 0.05 either way), on the streams that emit a standard error at the row. Reference: that Monte Carlo spread, and the coverage of the true slope by `coef +- 1.96 se_coef`.

  | features, log-sd of the weights | row 23 | row 30 | row 45 | row 80 | row 160 | row 400 |
  |---|---|---|---|---|---|---|
  | 10, 1.5 (two seeds) | few streams | 0.53, 0.42 | 0.64, 0.60 | 0.84, 0.85 | 1.03, 1.00 | 1.13, 1.12 |
  | 10, 1.5, build of 2026-12-13 | | 1.36, 1.27 | 1.54, 1.30 | 1.58, 1.52 | 1.45, 1.37 | 1.32, 1.36 |
  | 5, 1.5 | 0.61 | 0.70 | 0.81 | 0.97 | 1.09 | 1.07 |
  | 10, 1.0 | 0.46 | 0.64 | 0.83 | 0.96 | 1.02 | 1.05 |
  | 5, 1.0 | 0.75 | 0.88 | 0.94 | 1.02 | 1.04 | 1.04 |
  | 3, 1.0 | 0.88 | 0.93 | 0.99 | 1.01 | 1.01 | 1.00 |
  | 10, equal weights | 0.95 | 0.96 | 0.98 | 1.00 | 0.99 | 0.99 |

  Coverage at a nominal 0.95 follows: 0.50 to 0.63 at row 30 and 0.85 to 0.86 at row 80 for ten features at log-sd 1.5; 0.87 at row 30 for five features at log-sd 1.
- **Variation:** the same ratio with the median standard error over a robust spread (interquartile range over 1.349) agrees within 0.05 except at row 30 of the first cell (0.34 to 0.47), so the under-read is not an artefact of a few wild streams. Split by whether the row's prediction is served: on served streams the ratio is 0.96 at row 80 (ten features, 1.5), 0.86 and 0.90 at rows 23 and 30 (five features, 1.0), 0.88 at row 45 (ten features, 1.0), 0.89 and 0.92 at rows 23 and 30 (three features, 1.0), with coverage 0.87 to 0.93; on withheld streams it is 0.42 to 0.81.
- **Mechanism:** not read (the deflator at `crates/rheon-core/src/ewridge/warmup.rs:13` and the earlier findings it rests on were taken from the entry). The change of sign between the two builds is measured above.
- **Severity:** Medium, as filed: a diagnostic that under-states its own uncertainty, mostly on rows whose predictions are withheld (up to 2.4 times), and by 4% to 14% on the first served rows.
- **Note:** both statements are right about what they ran and the "not reproduced" is too broad. What decides the reading is Kish's size against the number of unknowns `p`: the ratio is about 0.45 to 0.65 while Kish's size is near `p`, 0.75 to 0.9 at two to three times `p`, and within 5% from about four to five times `p`. [SLV-08](MODELS.md#slv-08)'s cells (ten features, log-sd 1.5) sit at 0.8 to 1.6 times `p` through row 80, so it reads 0.42 to 0.85; the other area's check at log-sd 1 reaches four times `p` by row 30 to 45 only with three or so features, and there I also get 0.93 to 1.00. At log-sd 1 with five or ten features the under-read is still present at row 30 (0.88 and 0.64), so "0.99 to 1.12 from row 30 on" does not hold as a general statement for log-sd 1. The other area's lead that `se_coef` reads low "at the first served rows" is also borne out in kind (0.86 to 0.92 on served streams), at about half the 22% it quotes. One thing neither entry says: when the noise variance truly is inversely proportional to the weight (precision weights), the newest build's `se_coef` over-reads by a factor that grows with the rows, 1.14 at row 80, 1.56 at row 160 and 2.14 at row 400 for ten features at log-sd 1.5 (coverage 1.000); it is calibrated for noise that does not depend on the weight. Not traced further.

### Part 2

<a id="v-gra-01"></a>
#### GRA-01: confirmed

- **Claim tested:** with `half_life` given and neither `schedule` nor `learning_rate`, `sgd`'s
  default step tracks at the half-life only under the squared loss; under the logistic and
  Poisson losses the memory is the half-life divided by the loss's curvature.
- **My run:** `gra01.py`. Two standard normal features (slopes 0.3 and -0.2), intercept `a0`
  jumping by +0.5 half-way, `half_life=300` on a row clock, 24,000 rows, seeds 101 to 105; the
  intercept is read from `coef` (`coef_every=0`), not from probe rows. Share of the jump taken up
  after 1, 2, 4 and 8 half-lives (an exponentially weighted fit gives 0.50, 0.75, 0.94, 1.00),
  and the rms error of the linear predictor over the settled stretch before the jump, beside the
  library's `glm` at the same half-life. Newest build:

  | loss, `a0` (curvature) | intercept before the jump | +1 H | +2 H | +4 H | +8 H | rms error, `sgd` | `glm` |
  |---|---|---|---|---|---|---|---|
  | squared, 0 (1) | 0.005 | 0.54 | 0.80 | 0.94 | 0.99 | 0.059 | |
  | logistic, 0 (0.24) | -0.019 | 0.15 | 0.27 | 0.54 | 0.78 | 0.073 | 0.121 |
  | logistic, -3 (0.047) | -2.70 | 0.02 | 0.03 | 0.08 | 0.16 | 0.572 | 0.278 |
  | logistic, -4.6 (0.0105) | -3.28 | -0.05 | -0.08 | -0.12 | -0.21 | 1.714 | 0.522 |
  | poisson, -2.5 (0.088) | -2.41 | 0.05 | 0.12 | 0.27 | 0.42 | 0.239 | 0.223 |
  | poisson, 0 (1.07) | -0.006 | 0.64 | 0.86 | 0.94 | 0.99 | 0.056 | 0.056 |
  | poisson, 3 (21) | 3.002 | 0.95 | 0.99 | 1.05 | 0.97 | 0.063 | 0.012 |

  At 1% events the intercept after 40 half-lives is 1.32 too high (events predicted about 3.7
  times too often) and is still drifting down, so the "share" is negative; at a mean count of
  20 the error variance is (0.063/0.012)² = 27 times `glm`'s. No row is withheld. The 2.2.0
  build and the build of 2026-12-13 give the same table to the digit.
- **Variation:** `half_life=1000` (80,000 rows): the same shares within a standard error
  (logistic at 1%: intercept -3.31, shares -0.06 to -0.21; Poisson at mean 20: 0.98 after one
  half-life), so the effect is in half-lives, as the curvature argument says. Under the build of
  2026-12-12 (constant step 0.01) the same script gives an intercept of -4.20 at 1% events and
  -3.00 at 5%: for rare events the present default is worse than the constant it replaced.
- **Mechanism:** read. `spec/pinned.rs` `sgd_decay_default` tests only that `schedule` and
  `learning_rate` are absent and the decay is finite, with no reference to `loss`; the rate in
  `sgd.rs` is `learning_rate / (1 + lam·W/u)^power` for every loss, and `step_cap` turns an
  over-large step into the normalised-LMS step. As the entry says.
- **Severity:** High, as filed. An ordinary configuration, every row served, a rare-event
  probability several times too large and a fit that does not follow a change.
- **Note:** the entry's 1.2% row (-3.03 against -4.50 after 30 half-lives) and my 1% row agree
  in kind and size. The "90 half-lives" in the title is the derived 1/c, not a measured
  convergence time; in my runs the rare-event fit had not converged at 40 half-lives. The
  quantile row of the entry was not rerun here (see [GRA-02](MODELS.md#gra-02)).

<a id="v-gra-02"></a>
#### GRA-02: confirmed

- **Claim tested:** under `loss="quantile"` and `loss="epsilon_insensitive"` the default step of
  `sgd` is a fixed amount of the target a row, so the fit is right at one target scale only.
- **My run:** `gra02.py`. 30,000 rows, four standard normal features (coefficients 0.8, -0.5,
  0.3, 0.6), Gaussian noise of sd 1, the target multiplied by a unit, seeds 211 to 213. RMSE of
  `pred` against the true conditional quantile over the last four fifths, in noise standard
  deviations; the unconditional level scores 1.16. Newest build:

  | spec (all else default) | y × 1e-4 | y × 1e-2 | y × 1 | y × 100 | y × 1e4 |
  |---|---|---|---|---|---|
  | quantile 0.5, no decay | 162 | 1.85 | 0.126 | 0.724 | 1.18 |
  | quantile 0.9, no decay | 267 | 2.26 | 0.114 | 0.97 | 1.57 |
  | epsilon-insensitive, no decay | 323 | 3.38 | 0.178 | 0.454 | 1.17 |
  | quantile 0.5, `half_life=1000` | 11.2 | 0.341 | 0.031 | 1.12 | 1.18 |
  | quantile 0.9, `half_life=1000` | 17.7 | 0.317 | 0.068 | 1.50 | 1.58 |
  | epsilon-insensitive, `half_life=1000` | 22.3 | 0.494 | 0.045 | 1.06 | 1.18 |
  | quantile 0.5, `learning_rate=0.01 × unit` | 0.126 | 0.126 | 0.126 | 0.126 | 0.126 |
  | squared loss, no decay / `half_life=1000` | 0.161 / 0.042 | same | same | same | same |
  | the solve-based `quantile` model, 0.5 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 |

  At unit scale with the noise made smaller (sd 1, 0.3, 0.1, 0.03): 0.126, 0.233, 0.416, 0.844
  without decay and 0.031, 0.059, 0.104, 0.193 at `half_life=1000`, against 0.019 at every
  level for the solve-based model. The 2.2.0 build and the build of 2026-12-13 give the same
  `sgd` numbers to the digit (only the solve-based control differs, 0.0187).
- **Variation:** another stream (four features, 30,000 rows, `half_life=1000` in place of 500)
  and the build of 2026-12-11, where the step was the constant 0.01 with or without a
  half-life: there the half-life rows equal the no-decay rows (161, 1.85, 0.126, 0.727, 1.18).
  So the defect predates the decay-matched default; that default only changed which constant.
- **Mechanism:** read. `dloss` returns `1{y < p} − tau` or a sign; `in_target_units` admits
  only the squared and Huber losses, so the target's spread reaches neither the step nor the
  clip for these losses; the rate formula has no scale. As the entry says.
- **Severity:** High, as filed. A default serving predictions 11 to 300 noise standard
  deviations off on a target in units of 1e-4, with no row withheld.
- **Note:** "nothing learned in 20,000 rows at units of 100" holds under a half-life (1.12
  against 1.16 for the unconditional level) and at units of 1e4; without decay at units of 100
  the fit is slow, not stuck (0.72 against 1.16 at 30,000 rows; the entry's own table shows 1.14
  against 1.50). My figures at 1e-4 are a little larger than the entry's (162 against 130)
  because my signal is smaller against the noise; same order.

<a id="v-gra-05"></a>
#### GRA-05: confirmed

- **Claim tested:** `fm` at its defaults runs away once the features' scale passes a small
  multiple of 1, depends on the target's unit, and is not changed by `half_life`.
- **My run:** `gra05.py`. 25,000 rows, four standard normal features multiplied by `s`, a linear
  target (0.4 + 0.7 z1 − 0.4 z2 + 0.2 z3) with noise sd 1 multiplied by `u`, no decay, seeds 411
  to 413; RMSE of `pred` against the true mean over the last four fifths, in noise standard
  deviations (mean of seeds). Newest build (the builder does not exist in the 2.2.0 build or
  the build of 2026-12-13):

  | features × s | 0.1 | 0.5 | 1 | 2 | 2.5 | 3 | 4 | 10 |
  |---|---|---|---|---|---|---|---|---|
  | default | 0.258 | 0.105 | 0.166 | 0.317 | 0.414 | 45,600 | 133,000 | 837,000 |
  | `init_std=1e-6` | 0.258 | 0.103 | 0.164 | 0.316 | 0.414 | 43,700 | 135,000 | 849,000 |

  | target × u (features at 1) | 1e-3 | 1e-2 | 1 | 10 | 100 | 1,000 |
  |---|---|---|---|---|---|---|
  | default | 0.194 | 0.179 | 0.166 | 38.2 (worst seed 114) | 68.2 | 8.05 |

  Every prediction is finite and served; the only reason code on any row is the first rows'
  `below_min_weight`. `half_life=50` against no decay: the largest difference in `pred` from
  row 1,000 on is exactly 0 on all three seeds, while `weight_sum` ends at 72.6 against 24,999.
- **Variation:** a target with a real pair term (+ 1.0·z1·z4) at unit scale: default 0.258,
  `learning_rate=0.001` 0.083, `schedule="adagrad"` 0.212, `sgd` (no pair term) 1.04; the same
  target with features × 3: 75,800; features × 0.1: 1.02 (as bad as `sgd` with no pair term, so
  the interaction is not learned); target × 100: 66.9; target × 1e-3: 0.194.
- **Mechanism:** read (`fm.rs` module text and the builder). The gradient is on raw `x`, the
  latent's own value multiplies its step, only `n_eff` and AdaGrad's sums decay, and the
  builder has no `standardize`. As the entry says. `0.01 · E|x|²` is 0.37 at `s = 3` with
  four features, inside plain LMS's stable range, so the linear part alone does not explain
  the runaway; the unchanged result at `init_std=1e-6` on a target with no pair term agrees
  with the entry's account of the latent recursion.
- **Severity:** High, as filed, with the entry's own caveat that the model is in no release.
  On this four-feature stream the edge is at a feature sd of 3 and the target-scale failure
  starts at a target sd of about 10, both ordinary inputs.
- **Note:** the entry's table has the edge at 4 with three features; mine is at 3 with four
  (the edge moves with the feature count, as `E|x|²` would suggest). The entry does not
  tabulate the target-scale case on a linear target; it is as large as the feature case in
  practical terms (38 to 68 noise standard deviations at × 10 and × 100).

<a id="v-gra-04"></a>
#### GRA-04: confirmed

- **Claim tested:** with `gamma` unset, `krls` serves nothing and admits no atom until its
  per-feature scale meets the precision bound, and on persistent features that takes thousands
  to tens of thousands of rows.
- **My run:** `gra04.py`. Two AR(1) features of stationary sd 1,
  `y = tanh(1.5 x1) + 0.5 cos(2 x2) + 0.2 e`, 30,000 rows, no decay, seeds 511 to 513; first
  served row, share of rows withheld, RMSE against the true function over the last 5,000 rows.

  | `phi` | first served row, newest build | share withheld | tail RMSE, default | tail RMSE, `gamma=0.5` (serves from row 1) | build of 2026-12-13: first served row; tail RMSE |
  |---|---|---|---|---|---|
  | 0 | 48, 64, 48 | 0.2% | 0.021, 0.020, 0.020 | 0.016, 0.019, 0.014 | 32; 0.021, 0.022, 0.014 |
  | 0.9 | 176, 224, 96 | 0.3 to 0.7% | 0.045, 0.013, 0.018 | 0.016, 0.011, 0.013 | 32; 0.063, 0.013, 0.034 |
  | 0.99 | 3,584, 1,920, 1,280 | 12%, 6%, 4% | 0.010, 0.009, 0.012 | 0.012, 0.011, 0.012 | 32; 0.646, 0.330, 0.456 |
  | 0.997 | 15,360, 7,680, 2,560 | 51%, 26%, 9% | 0.015, 0.015, 0.037 | 0.009, 0.010, 0.010 | 32; 0.768, 0.680, 0.755 |
  | 0.999 | 22,528, 12,288, 28,672 | 75%, 41%, 96% | 0.037, 0.026, 0.055 | 0.010, 0.018, 0.009 | 32; 0.638, 0.800, 0.976 |

  Every withheld row carries `not_identified`; no warning is raised for the wait. The 2.2.0
  build gives the newest build's numbers exactly.
- **Variation:** `gra04b.py`, 12,000 rows at `phi = 0.999`, four more seeds, with
  `emit_n_atoms=True`: no row served in four of four, and `n_atoms` is 0 on every row, so the
  rows before the freeze are not learned from, as the entry says.
- **Mechanism:** the builder's text read ("Opening rows before the freeze withhold predictions
  with `not_identified` and admit zero atoms"); `krls/scale.rs` read at its header only (dyadic
  blocks, a delete-one-block jackknife of `ln s_j`, at least eight closed blocks before the
  test), which fits first-served rows that are multiples of powers of two and grow with the
  features' memory.
- **Severity:** High, as filed: a default withholding most of a stream on ordinarily persistent
  features, where an explicit `gamma` serves from the first row at the same or better accuracy.
- **Note:** the entry's "Since: the newest build" is too late. The 2.2.0 release behaves
  identically (the commit the entry names is an ancestor of the `v2.2.0` tag), so this is in a
  release. The withheld share varies widely by seed (41% to 96% at 0.999), so a two-seed range
  understates the spread. One thing the entry does not mention: after the freeze the model
  raised its scale-drift warning in two of the fifteen default runs, on stationary streams
  (`gra04c.py`: `phi = 0.9`, seed 511, and `phi = 0.997`, seed 513; a variance ratio of 4.10 and
  4.00 against the frozen scale), and those two are the worst seeds of their rows (tail RMSE
  0.045 and 0.037). So the wait does not always buy a scale that then holds.

<a id="v-tst-01"></a>
#### TST-01: confirmed

- **Claim tested:** the equivariance test multiplies the step of the sign-valued losses, of
  AdaGrad and of `pa1` by the target's scale, so it passes while the defaults are wrong off
  unit scale.
- **My run:** read `tests/test_convergence_equivariance.py`: the header states "A parameter in
  the target's units is scaled with it", and the `Y_SCALE` table builds
  `sgd_adagrad` with `learning_rate=0.1 * c`, `sgd_quantile` and `sgd_epsilon_insensitive` with
  `learning_rate=0.01 * c`, and `pa1` with `c=1.0 * c`. No entry of the table runs those
  builders at their default step with `c` other than 1. Then `gra02.py` and `tst01.py`
  (30,000 rows, four unit features, noise sd 1, three seeds each): out-of-sample mean absolute
  error over that of the true conditional median (the unconditional median scores 1.53),
  newest build and the build of 2026-12-13, identical:

  | spec | y × 1e-4 | y × 1 | y × 100 |
  |---|---|---|---|
  | `sgd(loss="quantile", quantile=0.5)`, no decay | 156.9 | 1.008 | 1.231 |
  | the same, `half_life=2000` | 5.83 | 1.001 | 1.527 |
  | `sgd(loss="epsilon_insensitive")`, no decay | 313.9 | 1.016 | 1.095 |
  | `sgd(schedule="adagrad")`, no decay | 1.411 | 1.034 | 1.545 |
  | `sgd(schedule="adagrad", learning_rate=0.01 × unit)` | 1.034 | 1.034 | 1.034 |
  | `pa(mode="pa1")`, `half_life=2000` | 1.499 | 1.467 | 1.014 |
  | `pa(mode="pa1", c=unit)`, `half_life=2000` | 1.467 | 1.467 | 1.467 |
  | `sgd()` squared, `half_life=2000` | 1.001 | 1.001 | 1.001 |

- **Variation:** the rows with the step multiplied by the unit are the test's own construction:
  they are scale-free to four digits, which is why the test holds to the bit. A search of the
  Python tests for the two sign-valued losses found no test that runs the default rate on a
  target away from unit scale (search by reading the matches, not exhaustive).
- **Mechanism:** read; matches the entry (the cited lines are the four table entries).
- **Severity:** the output defect is [GRA-02](MODELS.md#gra-02)'s and is High there. As a finding about the tests I
  would file it Medium and merge its evidence into [GRA-02](MODELS.md#gra-02) (and [GRA-03](MODELS.md#gra-03) for AdaGrad): a test that
  cannot fail is the reason the default survived, not a second wrong output.
- **Note:** the entry's "125 times" is 157 on my stream (same order). Its "learns nothing in
  20,000 rows on a target in price units" is exact only under a half-life (1.527 against 1.53);
  without decay the fit at × 100 has moved part of the way (1.23). The `pa1` row is unit
  dependence in the other direction: the default `c = 1` is poor at unit scale already (1.47,
  close to no model, on this noisy stream) and best at × 100, so it is a different matter from
  a default that is "right only near 1".

<a id="v-cls-01"></a>
#### CLS-01: confirmed

- **Claim tested:** `multinomial` and `ordinal` withhold a whole row when the rarest class's
  log-odds are imprecise, so a rare class under a half-life nulls much of a stream, and a class
  that stops arriving under a half-life nulls the rest of it.
- **My run:** `cls01.py`, newest build (neither builder exists in the 2.2.0 build or the build
  of 2026-12-13). 16,000 rows, three standard normal features, seeds 611 and 612, unit weights;
  the softmax (three classes) or cumulative-logit (four classes) truth with the rare class's
  intercept or top threshold set; everything else default. Shares are of rows 500 on; "excess"
  is the mean log loss less that of the true probabilities, the withheld rows scored from a
  second run with `max_se=float("inf")`.

  | model | half-life | rare class's share | served, default | served, `max_se=inf` | excess, rows the default withholds | excess, rows it serves |
  |---|---|---|---|---|---|---|
  | `multinomial` | none | 0.0007 | 0.676 | 0.974 | +0.0012 (4,630 rows) | +0.0003 |
  | `multinomial` | 2000 | 0.0007 | 0.481 | 0.974 | +0.0011 (7,648) | +0.0006 |
  | `multinomial` | 500 | 0.0089 | 0.971 | 1.000 | +0.0072 (446) | +0.0029 |
  | `multinomial` | 500 | 0.0007 | 0.095 | 0.551 | +0.0026 (7,058) | +0.0028 |
  | `multinomial` | 100 | 0.095 | 0.999 | 1.000 | (21 rows) | +0.0138 |
  | `multinomial` | 100 | 0.024 | 0.844 | 1.000 | +0.0214 (2,423) | +0.0118 |
  | `multinomial` | 100 | 0.0089 | 0.389 | 0.972 | +0.0145 (9,030) | +0.0100 |
  | `multinomial` | 50 | 0.024 | 0.494 | 0.993 | +0.0307 (7,746) | +0.0197 |
  | `ordinal` | 500 | 0.0015 | 0.587 | 0.857 | +0.0010 (4,186) | +0.0019 |
  | `ordinal` | 100 | 0.0107 | 0.828 | 0.968 | +0.0113 (2,174) | +0.0086 |
  | `ordinal` | 50 | 0.0107 | 0.465 | 0.784 | +0.0185 (4,947) | +0.0171 |

  Every withheld row carries `not_identified` and nothing else.
- **Variation:** a class (share about 0.2 in `multinomial`, the top class in `ordinal`) that
  arrives for 4,000 rows and then stops. Share served in rows 4,000 to 5,000, 5,000 to 8,000
  and 8,000 to 16,000: no half-life 1, 1, 1 for both models; `half_life=500`: 1.000, 0.824,
  0.000 (`multinomial`) and 1.000, 0.856, 0.000 (`ordinal`); `half_life=100`: 0.434, 0, 0 and
  0.474, 0, 0. With `max_se=float("inf")` the last stretch is still 0.033 and 0.045 served at
  500 and 0 at 100, so no setting keeps the model serving once a declared class has decayed
  away.
- **Mechanism:** read (`multinomial/gate.rs`). One boolean for the row; a loop over every pair
  `a < b` returns `false` at the first contrast whose reading exceeds the bound; the builder's
  text says the bound applies to "each class contrast ... and each class's share, on the
  log-odds scale" and that "a class with no row is never placed". As the entry says. The
  `ordinal` code was not read.
- **Severity:** High, as filed (most of a stream withheld in an ordinary configuration), with
  the caveat that both models are in no release.
- **Note:** "as accurate as the served ones" is nearly but not exactly what I see: where many
  rows are withheld their excess log loss is 1.0 to 1.8 times that of the served rows (for
  example +0.0145 against +0.0100, +0.0307 against +0.0197), and four times in the no-decay row
  where both are tiny. All are small against the loss of withholding; the entry's conclusion
  holds, its wording is slightly generous. My `ordinal` served shares are higher than the
  entry's at comparable settings (0.59 against 0.19 at a half-life of 500) because my rare
  class is less rare (0.0015 against 0.0006); the direction and the mechanism are the same.

<a id="v-cls-02"></a>
#### CLS-02: confirmed, smaller

- **Claim tested:** `ew_class` serves from row `k + 1` of the stream with class densities that
  are confidently wrong, and gives a declared class that has not yet arrived probability 0.
- **My run:** `cls02.py early`. Three Gaussian classes (shares 0.45, 0.35, 0.20) with one
  correlated covariance of mean variance 1 and means 0.7 apart in each coordinate, 16 streams
  of 2,000 rows (seeds 700 to 715), `half_life=inf`, `precision_prior=0.1`, all else default.
  Mean log loss over served rows where the realised class had a positive probability; the
  count of served rows with `p(realised) < 1e-6`; "shares" is the out-of-sample Laplace
  estimate from class counts alone. Identical under the newest build, the 2.2.0 build and the
  build of 2026-12-13.

  | features | rows | `"full"` | `"tied"` | `"diag"` | shares | truth | `p(realised) < 1e-6`, full / tied / diag |
  |---|---|---|---|---|---|---|---|
  | 3 | 0-50 | 4.72 | 1.54 | 3.00 | 1.08 | 0.62 | 68 / 21 / 41 of 736 |
  | 3 | 50-200 | 0.76 | 0.70 | 0.83 | 1.05 | 0.67 | 0 of 2,400 |
  | 6 | 0-50 | 9.72 | 1.17 | 3.33 | 1.08 | 0.31 | 111 / 16 / 39 of 688 |
  | 6 | 50-200 | 0.59 | 0.33 | 0.70 | 1.06 | 0.28 | 10 / 0 / 1 of 2,400 |
  | 12 | 0-50 | 25.6 | 1.08 | 2.95 | 1.10 | 0.04 | 153 / 13 / 25 of 592 |
  | 12 | 50-200 | 1.60 | 0.06 | 0.56 | 1.05 | 0.03 | 43 / 1 / 1 of 2,400 |
  | 12 | 200-1000 | 0.043 | 0.034 | 0.39 | 1.05 | 0.031 | 0 of 12,800 |

  First served row (0-based) 4, 7 and 13, that is, after `k + 1` labelled rows, in all 16
  streams. In the first 50 rows 7 (3 features) and 6 (6 features) served rows gave the realised
  class a probability of exactly 0.
- **Variation:** a declared class made to arrive only from row 300 (3 features, `"full"`, three
  seeds): `p_c` is exactly 0 on every row before it and on its first row (infinite log loss
  there), and on its second row 1e-3, 3e-6 and 3e-15: a class of one row is scored by a
  density made of the ridge alone, which the entry does not mention.
- **Mechanism:** the builder's text read ("0.0 for any class not yet seen"; `below_min_weight`
  "until the labeled rows meet `min_weight`"), and the configuration's single `min_weight` on
  all labelled rows; the default floor of `k + 1` is observed, not read.
- **Severity:** High, as filed, at the margin: the failure is categorical (the realised class
  at under one in a million on a tenth to a quarter of the first rows served, exactly 0 for a
  new class) and silent, but it is confined to the first 50 rows a group for `"tied"` and
  `"diag"` and to about the first 200 for `"full"` with 12 features. With one long stream I
  would call it Medium; with many short groups it is High.
- **Note:** on my streams the sizes are smaller than the entry's (25.6 against 66.3 for 12
  features in rows 0 to 50, 1.60 against 3.80 in rows 50 to 200), same order and same ranking
  of the shapes. The `"tied"` shape is already close to the class-share baseline in the first
  50 rows and far better after; the finding is mainly about `"full"` and `"diag"`.

<a id="v-cls-03"></a>
#### CLS-03: confirmed

- **Claim tested:** the ridge `precision_prior` enters every class covariance as one number in
  raw squared feature units, so features in mixed units are misfit at any value that protects
  the first rows.
- **My run:** `cls02.py units` and `cls03b.py`. The streams of [CLS-02](MODELS.md#cls-02) with 6 features, 16,000
  rows, seeds 720 to 722; "mixed" multiplies the features by `[1, 1e-3, 1e3, 1, 1e-4, 1]`,
  which leaves the true probabilities unchanged. Mean log loss over rows 1,000 on. Identical
  under the newest build, the 2.2.0 build and the build of 2026-12-13.

  | shape | half-life | `precision_prior` | truth | unit scale | mixed units | largest change in a probability |
  |---|---|---|---|---|---|---|
  | `"tied"` | none | 1 | 0.279 | 0.280 | 0.633 | 0.986 |
  | `"tied"` | none | 0.1 | 0.279 | 0.280 | 0.630 | 0.986 |
  | `"tied"` | none | 1e-3 | 0.279 | 0.280 | 0.524 | 0.981 |
  | `"tied"` | none | 1e-6 | 0.279 | 0.280 | 0.283 | 0.367 |
  | `"tied"` | none | 1e-9 | 0.279 | 0.280 | 0.280 | 0.001 |
  | `"tied"` | 500 | 0.1 | 0.279 | 0.282 | 0.403 | 0.980 |
  | `"full"` | none | 0.1 | 0.279 | 0.281 | 0.662 | 0.984 |
  | `"full"` | none | 1e-6 | 0.279 | 0.281 | 0.284 | 0.385 |
  | `"full"` | 500 | 0.1 | 0.279 | 0.286 | 0.416 | 0.987 |
  | `"diag"` | none | 0.1 | 0.279 | 0.520 | 0.723 | 0.885 |

- **Variation:** by stretch (`"tied"`, 0.1, two seeds). Without decay the misfit does not fade
  within the stream: 0.567, 0.563, 0.559, 0.551 over rows 1,000-3,000, 3,000-6,000,
  6,000-10,000 and 10,000-16,000 against 0.22 at unit scale. At `half_life=500` it is gone
  after row 10,000 (0.562, 0.487, 0.275, 0.215), at 100 after row 3,000. So the entry's
  account holds: permanent on any practical length without decay (the ridge is `0.1 / n_c`
  against a variance of 1e-8), a long warm-up under a half-life.
- **Mechanism:** read. The cited lines form `cfg.precision_prior * scale` (or
  `* cov.precision_scale()`) and add it to the diagonal; the builder documents
  `omega_c = precision_prior * s_c`. As the entry says.
- **Severity:** Medium. A required keyword documented as being in squared feature units, so
  the user sets it; the defect is that one isotropic number cannot fit mixed units and that the
  builder's own example value (0.1) misleads. On the scale that is "wrong under a realistic
  edge (units)". I would settle the entry's "Medium to High" at Medium.
- **Note:** my baseline log loss is higher than the entry's (0.28 against 0.10: my classes
  overlap more), the excess is the same size (about +0.35). A very small value (1e-9) does
  restore the fit here; what it costs is the first rows of each class, which are [CLS-02](MODELS.md#cls-02)'s
  subject, so the two findings share a cure (a ridge relative to each feature's own variance).

<a id="v-frs-01"></a>
#### FRS-01: confirmed

- **Claim tested:** `sgt_regressor` and `sgt_classifier` use the sum of weights where a number of
  rows is meant, so a constant weight far from 1 either freezes the model at its start or makes
  it split on noise.
- **My run:** `frs01.py w`, newest build (no such builder in the 2.2.0 build or the build of
  2026-12-13). A planted stream of my own: 20,000 rows, four standard normal features,
  `f = 2` if `x1 < -0.5`, else `-1.5` if `x2 > 0.3`, else `0.5`, plus `0.5 x3`, noise sd 0.5; the
  label is `b` with probability `sigmoid(2 f)`; a null stream `y = 0.2 + N(0, 1)`, label `b`
  with probability 0.3. Seeds 811 and 812, second half, all settings default but `weight`. The
  best constant has rmse 1.41, the Bayes log loss is 0.32, the null stream's entropy 0.6109.

  | constant weight | regressor rmse, planted | distinct predictions, last 5,000 rows | classifier log loss, planted | null: regressor rmse (truth 0.2) | null: value changes in 20,000 rows | null: classifier log loss (range of `p_b`) |
  |---|---|---|---|---|---|---|
  | 0.01 | 1.480 | 1 | 0.6931 | 0.200 | 0 | 0.6931 (0.5 to 0.5) |
  | 0.1 | 0.497 | 7 | 0.4207 | 0.200 | 0 | 0.6212 |
  | 1 (and no weight column) | 0.233 | 19 | 0.3410 | 0.038 | 32 | 0.6146 (0.32 to 0.45) |
  | 10 | 0.245 | 112 | 0.3659 | 0.245 | 18,442 | 0.6380 (0.08 to 0.90) |
  | 100 | 1.064 | 1,052 | 0.6439 | 0.451 | 19,623 | 0.7804 (0.006 to 0.991) |

  At 0.01 every row is served the starting value (0, and probability 0.5); at 100 the
  regressor is 4.6 times worse than at unit weight on the planted stream and on the null
  stream errs by 0.45 of the noise sd where the unit-weight fit errs by 0.04.
- **Variation:** `grace_period = 200 c` and `gamma = c` set by hand: at `c = 0.01` the rmse is
  1.04 and 1.01 with two distinct predictions (not restored); at `c = 100` it is 0.161 and
  0.163 with 44 and 52 distinct predictions against 19 at unit weight, that is, the tree grows
  more than at unit weight, and on this stream that helps (0.16 against 0.23).
- **Mechanism:** read (`sgt.rs`). The attempt schedule compares `leaf.stats.n` (the weight
  sum) with `grace_period`; both evaluations require `total_w > 1.0`; the penalty is
  `2.0 * gamma / total_w`; the test is `f_stat = total_w * mean² / var` on
  `(1, total_w - 1)`. As the entry says.
- **Severity:** High as filed, on the clause that it breaks the repository's own rule (a
  weight sum is not a sample size; gates read Kish's size). On the output clause alone a
  weight column is a non-default setting and I would say Medium. The model is in no release.
- **Note:** the entry's statement that the hand-set `grace_period` and `gamma` "do not restore
  the unit-weight fit" is right, but at `c = 100` the departure on my stream is in the
  direction of a better fit, not a worse one: the over-stated F statistic splits more readily,
  which costs on noise (the null stream) and pays where there is structure. The damage at
  large weights is therefore carried mostly by the schedule (an attempt every two rows) and
  the penalty, the damage at small weights by all three.

<a id="v-frs-02"></a>
#### FRS-02: confirmed

- **Claim tested:** `sgt_regressor`'s default `gamma = 1` is an absolute penalty in the
  target's squared unit, so a target in small units never splits.
- **My run:** `frs01.py u`, newest build. The planted stream of [FRS-01](MODELS.md#frs-01) with the target
  multiplied by `s`, unit weights, defaults, seeds 811 and 812; rmse divided by `s`, second
  half (best constant 1.4145).

  | `s` | default `gamma = 1` | distinct predictions, last 5,000 rows | `gamma = s²` | `hoeffding_tree_regressor`, default |
  |---|---|---|---|---|
  | 0.001 | 1.4145 | 1 | 0.2327 | 0.2238 |
  | 0.01 | 1.4145 | 1 | 0.2327 | 0.2238 |
  | 0.1 | 0.4502 | 7 | 0.2327 | 0.2238 |
  | 0.3 | 0.2943 | 14 | 0.2327 | 0.2238 |
  | 1 | 0.2327 | 19 | 0.2327 | 0.2238 |
  | 10 | 0.2155 | 20 | 0.2327 | 0.2238 |
  | 1,000 | 0.2155 | 20 | 0.2327 | 0.2238 |

  At `s = 1`: `gamma = 0` gives 0.2248, 1 gives 0.2346, 10 gives 0.2939 (one seed).
- **Variation:** `s = 0.3` (a target sd of about 0.45) already loses 26% against the
  scale-free fit, so the effect starts well above "returns-sized" targets. The Hoeffding tree
  regressor on the same streams is the same to four digits at every `s`.
- **Mechanism:** read (`sgt.rs`: `penalty = 2.0 * gamma / total_w`, added to a loss change in
  the target's squared unit); the builder's default `gamma: float = 1.0` seen in its
  signature.
- **Severity:** High, as filed: at the defaults a target of sd 0.01 or less is served one
  constant (exactly the best constant's error), silently. The model is in no release.
- **Note:** nothing to correct. The prediction is not literally the starting value here (the
  rmse equals the best constant's, so the root's Newton step is taken); it is the absence of
  any split that the penalty causes.

<a id="v-frs-05"></a>
#### FRS-05: confirmed

- **Claim tested:** the leaf models of the tree regressors, forests and rules treat a weight as
  a step size and a count, so a constant factor on the weights changes the predictions at the
  defaults, while mean leaves are invariant.
- **My run:** `frs05.py`. The planted stream of [FRS-01](MODELS.md#frs-01) (noise sd 0.5), seeds 821 and 822, rmse
  against the planted function; all settings default but `weight` and those named. Newest
  build:

  | constant weight | 0.01 | 0.1 | 1 | 10 | 100 |
  |---|---|---|---|---|---|
  | `hoeffding_tree_regressor`, all rows | 0.321 | 0.304 | 0.260 | 0.312 | 0.333 |
  | the same, first 2,000 rows | 0.709 | 0.670 | 0.523 | 0.607 | 0.734 |
  | the same, second half | 0.214 | 0.202 | 0.196 | 0.229 | 0.214 |
  | `leaf_prediction="mean"`, second half | 0.2064 | 0.2072 | 0.2064 | 0.2064 | 0.2064 |
  | `leaf_prediction="model"`, second half | 0.334 | 0.227 | 0.192 | 0.318 | 0.524 |
  | `"model"` with `leaf_model="ridge"` | 0.161 | 0.223 | 0.373 | 0.417 | 0.442 |
  | `"model"` with `leaf_standardize=False` | 0.746 | 0.335 | 0.203 | 0.752 | 3.0e10 |
  | `hat_regressor`, second half | 0.215 | 0.206 | 0.205 | 0.223 | 0.215 |
  | `arf_regressor`, second half | 0.215 | 0.171 | 0.192 | 0.217 | 0.225 |
  | `amrules`, second half | 0.488 | 0.456 | 0.360 | 0.435 | 0.510 |

  A weight column of 1 equals no weight column to the bit. Against the unit-weight run single
  predictions of the default tree differ by up to 3.1 (weight 0.01) and 3.9 (weight 100), six
  to eight noise standard deviations; with mean leaves by at most 2.7e-15.
- **Variation:** the 2.2.0 build gives the same table for the Hoeffding tree (the other three
  builders are absent there). The build of 2026-12-13 shows the same leaf-model rows and, in
  addition, mean leaves that moved at a weight of 0.01 (0.91 in one prediction); the build of
  2026-12-11 moved the mean-leaf tree at every weight (0.22 to 1.42 in the second half), so
  the tree itself has since been made invariant and the leaf is what is left, as the entry
  says. Non-dyadic weights (0.1, 0.3, 3, 7) with mean leaves: at most 3e-15 on one seed
  (`frs05b.py`).
- **Mechanism:** read (`leaf_linear.rs`). `ew = 2 * learning_rate * w` and
  `alpha = ew / (1 + ew * norm2)`; the raw perceptron's gradient `2 (pred - y) w`; `std_of`
  needs `w_sum > 1.0` and divides by `w_sum - 1.0`; `pen = ridge / w_sum`. As the entry says.
- **Severity:** Medium, as filed: the default leaf, a constant factor on a weight column,
  20% (weight 10) to 28% (weight 100) more error over the stream for the default tree, 21% to
  42% for `amrules` in its second half, and a runaway only under a non-default pair of settings.
- **Note:** my sizes match the entry's (its 16% to 40%). Two things it does not tabulate: the
  ridge leaf moves the other way and by more (0.161 at a weight of 0.01, 0.442 at 100, against
  0.373 at 1: the penalty of "one unit of weight" is 100 rows at 0.01), and the adaptive
  forest's loss is the smallest of the four (17% at a weight of 100). In the second-half
  mean-leaf row the two-seed mean at a weight of 0.1 differs in the fourth digit (0.2072
  against 0.2064); the seed I checked is invariant to 2e-15, the other was not looked into.

<a id="v-frs-08"></a>
#### FRS-08: confirmed, smaller

- **Claim tested:** the Mondrian forests place cuts in proportion to each feature's raw extent,
  so with features in mixed units `amf_regressor` is no better than a constant and
  `amf_classifier` learns little.
- **My run:** `frs08.py`. The planted stream of [FRS-01](MODELS.md#frs-01) (regions on `x1` and `x2`, a slope on
  `x3`, `x4` pure noise), 12,000 rows, seeds 831 to 833, defaults, second half. Best constant
  rmse 1.418; Bayes log loss 0.335, the class shares alone 0.671. Newest build and the 2.2.0
  build, identical:

  | features multiplied by | `amf_regressor` rmse (three seeds) | `amf_classifier` log loss | `hoeffding_tree_regressor` rmse |
  |---|---|---|---|
  | 1 (the forests are the same to the digit at 1e3 and 1e-3 on all four) | 0.494, 0.467, 0.508 | 0.402, 0.399, 0.407 | 0.258, 0.240, 0.263 |
  | (1e-3, 1, 1e3, 50) | 1.420, 1.428, 1.434 | 0.595, 0.557, 0.584 | 0.279, 0.160, 0.231 |
  | (1, 1e-2, 1e2, 10) | 1.162, 1.169, 1.163 | 0.555, 0.530, 0.549 | 0.267, 0.233, 0.262 |
  | (1e3, 1e3, 1, 1): the region features large | 0.578, 0.586, 0.588 | 0.384, 0.391, 0.366 | 0.211, 0.256, 0.325 |
  | (1, 3, 0.3, 2): mild | 0.541, 0.512, 0.546 | 0.408, 0.404, 0.399 | 0.268, 0.233, 0.263 |

- **Variation:** the four other unit patterns above. The loss follows which feature is given
  the large unit: with the slope feature at 1e3 the regressor is at the best constant's error
  (1.42 to 1.43 against 1.418); with the region features large it loses only the slope (0.58
  against 0.49); a spread of units within a factor of ten costs about 9%. The build of 2026-12-11
  shows the same pattern (1.33 against 0.75 at common units).
- **Mechanism:** read. `range_extension` sums over features the raw distance of the point
  outside the node's box, and the regressor draws the cut's time from that sum; the builder's
  text says "Put features on comparable scales because cut rates depend on raw feature range
  extensions".
- **Severity:** High as filed is defensible (mixed units are the ordinary input, nothing at run
  time reports it, and the library's other tree models learn their scales); because the
  builder states the requirement I would accept Medium as well. I would not move it.
- **Note:** two overstatements on my streams. The regressor is at the constant's error, not
  above it by the entry's 8% (0.1% to 1% above here). The classifier does learn something in
  mixed units (0.56 to 0.60 against 0.67 for the class shares and 0.40 at common units),
  because here the feature that takes the cuts carries some signal; "learns nothing" is
  specific to a stream whose signal sits wholly on a small-unit feature. Separately, the
  Hoeffding tree regressor's error is not the same under a common factor on all features
  (per seed 0.240 against 0.160 or 0.256; three-seed means 0.254, 0.269 and 0.223 at factors
  1, 1e3 and 1e-3): larger than the entry's "at most 11%" on single seeds. Not pursued.

### Part 3

<a id="v-gar-02"></a>
#### GAR-02: confirmed

- **Claim tested:** Default `garch` never reports a variance on i.i.d. returns; every row reads `not_identified`, also with `warm_rows`.
- **My run:** `a_gar02.py`, own generator, seeds 7000 to 7005, 16,384 rows, the newest build. Four streams (normal sd 1; Student t(5) sd 1; normal sd 0.001; t(8) sd 0.02) under four settings (default, `warm_rows=500`, `dist="t"`, `variance_targeting=True`): **100.0% of rows withheld in all 96 runs** (minimum over seeds 100.0%). Reason column: `not_identified` on 99.6% of rows and `below_warm_rows` on 0.4% (the first 64) at the default; 97.0% and 3.0% with `warm_rows=500`. Independent fits of the same rows, QLIKE against the true variance over rows 500 on (0 is perfect): the mean square so far 0.00011 (normal), 0.00065 (t(5)), 0.00038 (t(8)); the `arch` package's GARCH(1,1) refitted every 500 rows on an expanding window and filtered forward out of sample 0.00049, 0.00210, 0.00117; an exponentially weighted mean square (0.94) 0.031, 0.079, 0.048. `a_since.py` (seeds 7100 to 7103): 100% withheld under the builds of 2026-12-11 and 2026-12-13, the 2.2.0 build and the newest.
- **Variation:** Two scales (sd 0.001 gives the same shares as sd 1, so the test is scale-free), three tail weights, variance targeting, the t likelihood: no setting short of another model serves a row.
- **Mechanism:** Read `garch/series.rs:399-409` (a fit whose likelihood ratio is under the try's cut returns through `wait`), `garch/fit.rs:1153` (`identified` is `lr >= lr_cut`), and the module text at `garch.rs:112-115`. The code does what the entry says: not rejecting constant variance and "no output" are the same branch.
- **Severity:** High, as filed. The whole stream is withheld at the defaults, and withholding protected nobody here: the constant-variance forecast it declines to give is within 0.0001 to 0.0007 QLIKE of the truth, 120 to 280 times better than the EWMA a user would fall back on.
- **Note:** The reference that matters is the mean square, not the unrestricted GARCH fit: on these streams the `arch` refit is three to four and a half times worse than the mean square (0.0005 against 0.0001 on normal rows), which is the cost of estimating two parameters that are not there. So "the unidentified fit is a good forecast" holds, but the constant-variance forecast is the better answer and the entry's own proposal names it first. The entry's statement that `bank.coef()` returns a withheld fit's parameters was not checked.

<a id="v-gar-01"></a>
#### GAR-01: confirmed

- **Claim tested:** At the defaults `garch` withholds 14% to 33% of a 16,384-row textbook GARCH(1,1) stream (85% on a weakly clustering one, nearly all at persistence 0.999), the withheld forecasts would have been good, and the wait buys nothing later.
- **My run:** `b_gar01.py`, own generator with a 2,000-row burn-in, seeds 7200 to 7205, 16,384 rows, the newest build; default against the library's `warm_rows=500`; references on the rows the default withholds from row 500 to its first served row: the `arch` package's zero-mean GARCH(1,1) refitted every 500 rows on an expanding window and filtered forward out of sample, an EWMA (0.94), and the mean square so far. QLIKE against the true variance, means over seeds.

  | stream (ω / α / β, shocks) | default: first served | withheld | reason on withheld rows | `arch` refit on those rows | library, `warm_rows=500` (share served) | EWMA | mean square |
  |---|---|---|---|---|---|---|---|
  | .05 / .08 / .90 normal | 2,048 (6 of 6) | 12.5% | `not_identified` (64 rows `below_warm_rows`) | 0.0082 | 0.0021 (0.68 to 1.00) | 0.0101 | 0.211 |
  | .02 / .03 / .95 normal | 4,096 (2), 8,192 (4) | 41.7% | same | 0.0028 | 0.0009 (0.54 to 1.00) | 0.0131 | 0.0224 |
  | .05 / .10 / .85 t(5) | 4,096 (4), 8,192 (2) | 33.3% | same | 0.0093 | 0.0031 | 0.0420 | 0.139 |
  | .25 / .05 / .70 normal (weak) | 8,192 (1), never (5) | 91.7% | same | 0.0006 | 0.0002 | 0.0247 | 0.0050 |
  | .01 / .06 / .93 t(7) | 4,096 (4), 8,192 (2) | 33.3% | same | 0.0084 | 0.0024 | 0.0118 | 0.281 |
  | .001 / .05 / .949 normal (P = 0.999) | 8,192 (1), never (5) | 91.7% | same | 0.0120 | 0.0008 | 0.0039 | 1.76 |

  What the wait buys later (rows after both starts serve, from the later of row 8,192 and the default's first row): default against `warm_rows=500` 0.00019 / 0.00018, 0.00018 / 0.00019, 0.00073 / 0.00073, 0.00024 / 0.00018, 0.00045 / 0.00047, 0.00021 / 0.00029: no difference beyond the scatter between seeds. `a_since.py` (seeds 7100 to 7103): first served rows 2,048 on the first stream and 4,096 or 8,192 on the second under the builds of 2026-12-11 and 2026-12-13, the 2.2.0 build and the newest.
- **Variation:** The first stream at scale 0.01 gives identical rows and scores (scale-free). Two parameter sets not in the entry (the t(7) stream, and persistence 0.999 at 16,384 rows): same picture, five of six seeds never start at 0.999.
- **Mechanism:** Read `garch/fit.rs:803-807` (the default's cuts are half of the plain ones, `1/Φ⁻¹(0.975)` on `1 − P`), `garch/series.rs:414-416` (`!f.se_ok` waits), `garch.rs:599-601` (`adaptive_cuts` only when no `warm_rows`, no `warm_span` and no decay), and the module text that records the reason for the halving. The code matches the entry. I did not recompute the standard errors from the expected information, so "which cut binds" is taken from the entry, not verified.
- **Severity:** High, as filed. 12% to 42% of a textbook stream and 92% of a weakly clustering or highly persistent one read null under one reason, and the same estimator under `warm_rows=500` serves those rows at 5 to 25 times the accuracy of the better running variance with no loss afterwards. Withholding cost the user; it protected nothing measurable.
- **Note:** Two corrections of size. (1) My seeds put the second stream at 41.7% (four of six at 8,192), above the entry's 32.5%: the range "14% to 33%" should read about 12% to 42%. (2) "5 to 60 times better than a running variance" holds for the library's own short start (4.8 to 15 times against the EWMA, more against the mean square), not for an independent batch fit taken from row 500: the `arch` expanding refit is only 1.2 to 4.7 times better than the EWMA on the textbook streams and is **worse** than the EWMA at persistence 0.999 (0.0120 against 0.0039), because a batch fit of 500 to 1,000 rows is itself poor. The library's short start does better than `arch` because it still waits (it serves 54% to 100% of those rows) and then learns online. So the case for an earlier start is sound, the case for serving any fit from 500 rows is not, and a forecast-based gate such as the entry proposes has to be what separates the two.

<a id="v-gar-03"></a>
#### GAR-03: confirmed

- **Claim tested:** A start is tried only when the rows seen have doubled, so a GARCH effect that begins late is served at the next power-of-two row, however long that is.
- **My run:** `c_gar03.py`, the newest build: i.i.d. normal rows up to an onset, then GARCH(1,1) (.05 / .08 / .90) of the same unconditional variance, seeds 7300 to 7302. First served row at the default, all seeds alike in every cell: onset 1,500 → 4,096; 3,000 → 4,096; 5,000 → 8,192; 9,000 → 16,384; 20,000 → 32,768; 40,000 → 65,536 (two seeds). With `warm_rows=500` and `warm_rows=1000`: 2,000, 4,000, 8,000, 16,000, 32,000, 64,000. Every withheld row reads `not_identified` (the first 64 `below_warm_rows`). The same GARCH from row 0 starts at 2,048 (five seeds) or 4,096 (one). Reference (`c_gar03b.py`, three seeds): a rolling `arch` GARCH(1,1) fit of the latest 2,000 rows, refitted every 500 rows and filtered forward out of sample, scores QLIKE 0.0016, 0.0016 and 0.0015 on the rows from onset + 2,000 to the first served row (rows 7,000 to 8,192, 11,000 to 16,384 and 22,000 to 32,768), against 0.017, 0.012 and 0.012 for the EWMA; the library returns null on all of them.
- **Variation:** Onsets 1,500 and 5,000 (not in the entry) and `warm_rows=1000`: the first served row is always the first doubling of the try size at least about 1,000 to 2,000 rows past the onset, so the rows withheld after the evidence is there grow in proportion to the age of the stream (2,600, 1,100, 3,200, 7,400, 12,800, 25,500).
- **Mechanism:** Read `garch/series.rs:382-390` (`tried = buffer.len() + dropped; since = 0`) and `:507-510` (`since += 1; return since >= tried`). As the entry says: the gap to the next try equals all rows seen so far, also once the buffer slides.
- **Severity:** High, as filed, though at the lower edge: it needs a series that starts quiet (a newly listed or pegged instrument, a group that changes character), which is realistic but not the common case; on it the cost is unbounded in the stream's age and a rolling fit of the same rows is seven to eleven times better than the EWMA. I would not object to Medium for the late effect alone; the early effect (served at 2,048 or 4,096 instead of when the cuts first pass) is part of [GAR-01](MODELS.md#gar-01)'s wait.
- **Note:** A batch fit of all rows so far is not the right comparison here (it mixes the two regimes and scored 0.02 to 0.05, level with the EWMA or worse, in `c_gar03.py`); the rolling fit is. The library's own buffer slides at 16,372 rows, so past that length its tries are rolling fits too, and the defect is only their spacing.

<a id="v-gar-04"></a>
#### GAR-04: confirmed

- **Claim tested:** `dcc` never reports a correlation on a panel whose conditional correlations are constant, and withholds 14% to 27% of the correlation rows of a true DCC stream.
- **My run:** `d_gar04.py`, own generator, seeds 7400 to 7402, 16,384 rows, `half_life="inf"` and nothing else set, the newest build. Constant correlation (three series with GARCH(1,1) margins, correlations 0.5 / 0.2 / −0.3): variances first served at row 2,048, **`corr_*` null on 100% of rows** in all three seeds; reason column on those rows `not_identified` (16,256 rows) and `below_warm_rows` (the first 128), also on the rows whose variances are served. Reference on the same rows from row 500 on, RMSE against the true correlation of the first pair: the sample correlation so far of the raw returns 0.017 to 0.024; the sample correlation so far of the returns divided by an EWMA volatility (a constant-conditional-correlation estimate) 0.010 to 0.015. True DCC (α .04, β .94, same margins): first correlation at rows 4,608, 4,608 and 2,560, 28.1%, 28.1% and 15.6% of correlation rows withheld, reason `not_identified`; RMSE on served rows 0.015 to 0.028 against 0.14 to 0.16 for either running estimate. Under the 2.2.0 build and the build of 2026-12-13 (8,192 rows): the same first rows, constant correlation never served.
- **Variation:** Two series at correlation 0.5: never. `margins="none"` on standardized constant-correlation data: never (so the margins' wait is not the cause). `warm_rows=500, margin_warm_rows=500`: variances from row 500 or 1,000, correlation never.
- **Mechanism:** Read `dcc.rs:1165-1186` (`try_start`: a fit that fails `identified`, the likelihood-ratio test against constant correlation, returns withheld; then the standard-error test, adaptive at the default) and `:1353` (the reason). It matches the entry. The module text at `dcc.rs:10-17` and `:880-887` adds something the entry does not use: for a **margin** whose start never rejects constant variance, `dcc` already reasons that "the likelihood ratio that does not reject says that model is adequate, and it is identified", and standardizes by the running mean square. The same argument is not applied one level up, to the correlation, nor in `garch` itself ([GAR-02](MODELS.md#gar-02)).
- **Severity:** High, as filed. The model's own null hypothesis, a common case for a panel, gets no correlation at any length at the defaults, while a running estimate of the same rows is within 0.01 to 0.02 of the truth. On the true DCC the withheld quarter is costly in the other direction: the served rows are five to ten times closer than the running estimates.
- **Note:** The entry's "14.1% to 26.6%" is 15.6% to 28.1% on my seeds: the same size. The reason column does not distinguish "variances served, correlation waiting" from "nothing served": both read `not_identified`.

<a id="v-gar-05"></a>
#### GAR-05: confirmed

- **Claim tested:** The targets of one `garch` spec share one state cap for their start buffers, so with sixteen true GARCH(1,1) targets most never start, and the reason reads `not_identified` (also filed as [DEC-04](CROSS-CUTTING.md#dec-04)).
- **My run:** `e_gar05.py`, own generator, seeds 7500 to 7531, independent GARCH(1,1) series (.05 / .08 / .90), 12,000 rows, one spec with `T` targets, the newest build. Each series in a spec of its own starts at row 2,048 (fifteen) or 4,096 (one). In one spec at the default cap: `T` = 4 and 8, all at 2,048; `T` = 10, all start but two wait until 4,096 and 8,192; `T` = 12, **3 of 12 never start** and four more wait until 4,096 or 8,192; `T` = 16, **14 of 16 never start**; `T` = 32, **32 of 32 never start**. The reason column of the 16- and 32-target runs holds `not_identified` on 11,936 rows and `below_warm_rows` on 64, nothing else. With `max_state_bytes=2**20` all sixteen start at the rows they start at alone; with `2**21` all thirty-two. The 2.2.0 build and the build of 2026-12-13 give the same rows.
- **Variation:** A stronger process (.10 / .12 / .85; alone it starts at 1,024 or 2,048) and 24,000 rows: at sixteen targets 3 never start and four wait until 4,096 to 16,384; at thirty-two targets none starts. So the number of targets at which the output disappears depends on the process (about 12 to 16 for a textbook one, 16 to 32 for a strong one), but it is reached either way. `warm_rows=500` with sixteen targets at the default cap: all sixteen start at rows 500 or 1,000, so an explicit start also cures it (the entry names only the cap).
- **Mechanism:** Read `garch/series.rs:893-902` (`bound`: the cap less 16 bytes over the number of targets, then over 16 bytes a row) and the module text at `garch.rs:182-190` (16,372 rows for one target, 8,181 each for two). 256 KiB over sixteen targets is 1,023 rows each, under the roughly 2,048 the default cuts need. The reason comes from `own_reason` (`garch.rs:1233-1238`), which has no branch for a buffer at its bound. Matches both entries.
- **Severity:** High; I would move [GAR-05](MODELS.md#gar-05) from Medium to the High of [DEC-04](CROSS-CUTTING.md#dec-04). The two entries are one defect and should carry one severity: a basket of a dozen or more series in one spec, at the defaults, gets no variance for most or all targets at any stream length, and the reason given points away from the one setting that cures it. Each withheld series is one the library serves from row 2,048 when it stands alone, so the withholding protects nothing.
- **Note:** Neither entry says that at ten to twelve targets the damage is partial and looks like slow starts (8,192 where the series alone gives 2,048), which is harder to notice than a null column. The reason column is one per spec, so it reads `not_identified` on every row while any target waits, and cannot say which.

<a id="v-dec-04"></a>
#### DEC-04: confirmed

- **Claim tested:** The same as [GAR-05](MODELS.md#gar-05), with the table by number of targets and the statement that `garch` has no `above_max_state_bytes` reason.
- **My run:** `e_gar05.py`, as under [GAR-05](MODELS.md#gar-05). My counts of targets that never start in 12,000 rows, against the entry's (other seeds): 0 of 8 (entry 0), 0 of 10 (2), 3 of 12 (6), 14 of 16 (15), and 0 of 16 at `max_state_bytes=2**20` (0). The reasons in the sixteen-target run are `below_warm_rows` (64) and `not_identified` (11,936), as the entry says.
- **Variation:** As under [GAR-05](MODELS.md#gar-05) (a stronger process moves the cliff to between 16 and 32 targets; `warm_rows=500` cures sixteen targets at the default cap).
- **Mechanism:** As under [GAR-05](MODELS.md#gar-05); `grep` of `garch.rs` finds no state-cap reason among the model's own reasons.
- **Severity:** High, as filed.
- **Note:** The entry's side observation (a series that starts at 4,096 alone and at 2,048 among eight) did not appear on my seeds; I saw the opposite direction only (later starts under a smaller share). One series of mine started at row 8,192 from a 1,023-row sliding buffer, so a capped buffer can still pass by chance; "never" is over the lengths run.

<a id="v-arm-02"></a>
#### ARM-02: confirmed

- **Claim tested:** At the defaults `sarima` withholds every row of white noise fitted as `(1,0,1)` and of an AR(1) fitted as `(2,0,1)`, and the first 1,200 to 2,800 rows of a weak ARMA(1,1), though the forecast is well determined.
- **My run:** `f_arm02.py`, own generator with a 500-row burn-in, seeds 7600 to 7603, 6,000 rows, innovation variance 1, the newest build, defaults (`max_se=0.1`, no decay). Reference: statsmodels `SARIMAX` (`trend="n"`) of the same orders fitted on the first 300 and the first 1,000 rows, its parameters filtered over the rest; one-step mean squared error on the later rows (two seeds), beside that of predicting 0 on the same rows.

  | stream, fitted as | rows withheld | first served | reason column on withheld rows | statsmodels from 300 / 1,000 rows | predicting 0 |
  |---|---|---|---|---|---|
  | white noise, `(1,0,1)` | 100% (4 of 4) | never | `not_identified` 64% to 99.9%, `on_bound` 0% to 35%, `not_converged` up to 0.4% | 0.970 / 0.977; 1.037 / 1.014 | 0.963; 1.016 |
  | AR(1) 0.5, `(2,0,1)` | 100% (4 of 4) | never | `not_identified` 60% to 99.8%, `on_bound` 0.1% to 40% | 0.970 / 0.977; 1.039 / 1.016 | 1.255; 1.361 |
  | AR(1) 0.8, `(2,0,1)` | 100% (4 of 4) | never | the same two | 0.965 / 0.976; 1.036 / 1.015 | 2.58; 2.86 |
  | MA(1) 0.4, `(1,0,2)` | 100% (4 of 4) | never | the same two | 0.973 / 0.976; 1.038 / 1.016 | 1.09; 1.18 |
  | ARMA(0.5, −0.3), `(1,0,1)` | 20.6%, 30.8%, 30.8%, 30.8% | 1,233, 1,850, 1,850, 1,850 | `not_identified` | 0.969 / 0.977; 1.039 / 1.017 (library on served rows 0.974; 1.001) | 1.005; 1.073 |
  | ARMA(0.6, 0.4), `(1,0,1)` | 1.8% to 2.7% | 108 to 162 | `not_identified` | as the library | 2.39; 2.63 |
  | white noise, `(1,0,0)` | 2.3% | 140 | `not_identified` | as the library | |

  The innovations of the two reference seeds have realized variance 0.963 and 1.016 over the scored rows, so the statsmodels fit from 300 rows is within 0.7% to 2.3% of the best possible on every stream, and on the AR(1) and MA(1) streams the only forecast the library leaves the user (none; 0 if they fill) has 12% to 176% more error. The 2.2.0 build and the build of 2026-12-13 give the same shares, first rows and reasons on all 32 runs.
- **Variation:** White noise at standard deviation 0.01: identical shares (scale-free). Two over-specified cases not in the entry, AR(1) 0.8 as `(2,0,1)` and MA(1) 0.4 as `(1,0,2)`: never served. So the pattern is general: any model with one autoregressive and one moving-average order more than the data needs is withheld for ever.
- **Mechanism:** Read `sarima/est.rs:1240-1262` (each coefficient's standard error against the bound), `:1280-1285` (`NotIdentified`, `OnBound`), `:1294-1312` (the likelihood-ratio test against the model with one of each order removed; a statistic under the cut returns `NotIdentified`) and `:1157-1165` (the cut, χ²₂ at 0.001 spent over tries). It matches the entry: the second test asks that the written orders be necessary, which a true smaller model never satisfies.
- **Severity:** High, as filed. Fitting one order too many is what a user does when the order is not known, and the result is a null column for the whole stream at the defaults, where an independent fit of 300 rows forecasts within 1% to 2% of the optimum. The withholding protects only the reported coefficients, not the prediction.
- **Note:** The weak ARMA(1,1) waits 1,233 to 1,850 rows on my seeds (the entry has up to 2,775); the same size. I did not test `(2,0,2)` on white noise, where the entry reports one seed passing by chance and also reports that a 100-row fit forecasts badly (2.3 times), so I neither confirm nor dispute that some gate is needed at small counts. The entry's per-row cost while withheld was not measured.

<a id="v-arm-03"></a>
#### ARM-03: confirmed, smaller

- **Claim tested:** `sarima` `(1,0,0)` with a column of ones (the documented way to give it a mean) never starts for a series with a level and `phi` of 0.9 or more; without the constant the forecast is 2% to 37% worse than `ar`'s.
- **My run:** `g_arm03.py` and `g_arm03b.py`, own generator, `y = 10 + AR(1)`, innovation variance 1, 40,000 rows, the newest build, defaults. With the constant feature, first served row over six seeds (7710 to 7715): **`phi = 0.9`: 23,894, 19,052, 9,368, 14,210, 33,578, 9,368 (23% to 84% of rows withheld, never 100%)**; `phi = 0.92`: never, six of six; `phi = 0.95`: never, six of six. Reason column: `not_identified` on all withheld rows. At `phi = 0.5` it first serves at rows 365 and 548, at 0.7 at 1,233 and 1,850, at 0.8 at 1,850 and 4,163. On the same series `ar(lags=1, half_life="inf")` serves from row 7 at mean squared error 0.98 to 1.02 of the innovation variance over the second half, and statsmodels `ARIMA(1,0,0)` with a constant, fitted on the first 1,000 rows and filtered over the rest, scores the same to the third decimal (0.984 to 1.018). Without the constant: `on_bound` until row 1,598 or 2,397, then served at 1.335 and 1.368 (`phi` 0.5; `ar` 0.993 and 1.014), 1.111 and 1.087 (0.8; 1.002 and 0.982), 1.053 and 1.067 (0.9; 1.003 and 1.015), 1.026 and 1.040 (0.95; 1.003 and 1.015): 2.3% to 35% worse than `ar`, as the entry says. The 2.2.0 build and the build of 2026-12-13 give the same first rows at all three `phi`.
- **Variation:** A level of 0.5 instead of 10 (`phi` 0.9): with the constant the same late start (the test does not depend on the level); without it, served from row 93 at 1.006. A level of 100 with innovation sd 0.1: without the constant **every row is withheld `on_bound`** (not in the entry: there is then no route to a forecast at all short of differencing); with it, as before. `max_se=0.3` at `phi = 0.9`: first served at row 1,850. `max_state_bytes=2**21` at `phi = 0.9`: first served at 14,052 against 14,210, so at 0.9 the buffer is not what binds.
- **Mechanism:** Read `sarima/est.rs:1246-1262`: a constant regressor's standard error is scaled by its root mean square over the innovations' spread and held to `max_se`, as the entry says; the derived need `(10/(1 − phi))²` rows is 10,000 at 0.9, 15,625 at 0.92, 40,000 at 0.95, and the buffer holds about 9,700 rows with one regressor (not recomputed from the code; taken from the entry). My runs fit that arithmetic better than the entry's table does: at 0.9 the need sits at the buffer's size, so the test passes on some windows and the start comes late; from 0.92 it is out of reach. The docstring's advice was read at `python/rheon/_spec_sarima.py:46-49`.
- **Severity:** High, as filed, with the threshold corrected. From `phi` about 0.92 the documented configuration returns nothing at any length, and at 0.9 it withholds a quarter to five sixths of a 40,000-row stream, on series a plain `ar` forecasts at the optimum from row 7; the alternative without the constant is either biased (up to 35% more error) or, for a level large beside the innovations, withheld for ever too.
- **Note:** The entry's "0 of 40,000 at `phi = 0.9`" did not reproduce: eight of my eight seeds at 0.9 start, between rows 9,368 and 33,578. "Never" holds from about 0.92. The title should say "0.92 or more" or "long-delayed at 0.9, never above".

<a id="v-arm-01"></a>
#### ARM-01: confirmed

- **Claim tested:** `dynamic_factor` at its defaults (`fit_intercept` on) loses a persistent common factor: loadings collapse, variances inflate, one-step error up to 4.7 times the reachable one; `fit_intercept=False` does not.
- **My run:** `h_arm01.py`, own generator, seeds 7800 to 7803, eight series on one AR(1) factor with unit innovation variance, loadings uniform on 0.5 to 1.5, idiosyncratic variance 1, true means 0, 6,000 rows, `factors=1` and nothing else set, the newest build. Reference: my own Kalman filter at the true parameters; one-step mean squared error over the second half as a ratio to it.

  | `phi` | default, four seeds | `fit_intercept=False` | true filter with first-half sample means |
  |---|---|---|---|
  | 0.7 | 1.000, 1.000, 1.000, 1.000 | 1.000 | 1.000 |
  | 0.9 | 1.000, 1.002, 1.002, 1.001 | 1.000 | 1.000 |
  | 0.95 | 1.003, 1.011, 1.028, 1.008 | 1.000 | 1.000 |
  | 0.98 | 1.074, 1.129, **3.528**, 1.126 | 1.000 to 1.001 | 1.000 to 1.001 |
  | 0.99 | 1.358, 1.694, **4.223**, 1.991 | 1.000 to 1.001 | 1.000 to 1.001 |

  Nothing is withheld: predictions are served from row 16 to 64 and no row of the second half is null, so there is no reason column to read. Fitted parameters at the last row, `phi = 0.98`, third seed: first two loadings 0.10 and 0.05 where the truth is 1.28 and 0.66, their `sigma2` 21.9 and 6.5 where the truth is 1. The parameters are off before the predictions are: at `phi = 0.95` the fitted `sigma2` of the first series is 1.16 to 2.16.
- **Variation:** (1) Five series and 24,000 rows: the default's ratio is 1.07 to 2.97 at `phi = 0.98` and 1.43 to 2.84 at 0.99, so four times the rows do not cure it. (2) True means of 5 instead of 0: the default's numbers are identical to the zero-mean run (it is translation-invariant), and `fit_intercept=False` is then 1.14 to 2.11 times the reference, so on data with unknown levels neither setting reaches it. (3) **A factor of unit unconditional variance** (innovation variance `1 − phi²`, so the factor is no larger than the noise): the default is 1.000 to 1.033 at every `phi`, and `fit_intercept=False` is no better (1.001 to 1.014). The defect needs a factor that is both persistent and large beside the idiosyncratic noise (variance 25 to 50 times it in the table above).
- **Mechanism:** Read the header of `dynamic_factor/em.rs:19-42`: the intercept is each series' running mean, the loading is solved from `c_i = Y_i,f − μ_i ρ_i S_f` over the uncentred factor moments, and the header records why the joint regression was dropped. That matches the entry's description. `start.rs` was not read, and I did not isolate the step that tips the recursion; that the intercept is the cause rests, as in the entry, on the contrast with `fit_intercept=False`.
- **Severity:** High, as filed. Level-like panels (a yield curve, prices, activity indices) are exactly the strong persistent factor the defect needs, the default serves every row with an error 1.1 to 4.2 times the reachable one and collapsed loadings, and nothing reports it. The model is new in the newest build (it is absent from the 2.2.0 build and the build of 2026-12-13), so no released version carries it.
- **Note:** The entry does not state the factor's scale; its numbers reproduce with unit innovation variance and vanish with unit unconditional variance, which the entry should say, since it bounds the finding to strong factors. The entry's comparison with `DynamicFactorMQ` was not repeated; my "true filter with first-half means" column plays the same part and shows that fixed sample means cost nothing.

<a id="v-skt-01"></a>
#### SKT-01: confirmed

- **Claim tested:** `gmm` at the defaults never starts when cluster membership persists from row to row, and reports the whole stream as `not_converged`.
- **My run:** `i_skt01.py`, own design: three unit-covariance clusters in two dimensions with centres about 4 apart, features in their own unit (no rescaling), membership a Markov chain with a mean dwell, 60,000 rows, seeds 7900 to 7902, `half_life="inf"` (required) and nothing else set, the newest build. Reference: scikit-learn `GaussianMixture` fitted on the first 8,000 rows and applied to the rest, label accuracy against the truth.

  | mean dwell (rows) | `gmm`: share of rows labelled (three seeds) | first labelled row | reason column on withheld rows | scikit-learn, accuracy on rows 8,000 on |
  |---|---|---|---|---|
  | 100 | 0.000, 0.637, 0.092 | never, 21,796, 54,490 | `not_converged` 35% to 99.6% of all rows, `not_separated` up to 1.6% | 0.991 to 0.998 |
  | 200 | 0.000, 0.000, 0.000 | never | `not_converged` 98% to 99%, `not_separated` 1% to 2% | 0.991 to 0.998 |
  | 400 | 0.000, 0.000, 0.000 | never | `not_converged` 93% to 97%, `not_separated` 3% to 7% | 0.992 to 0.998 |
  | 1,000 | 0.000, 0.000, 0.000 | never | `not_converged` 86% to 93%, `not_separated` 7% to 14% | 0.990 to 0.998 |

  Where `gmm` does serve, its labels are right on 99.1% to 99.7% of rows, so the rows withheld would have been served correctly. The 2.2.0 build and the build of 2026-12-13 give the same shares and first rows at dwell 100 and 400.
- **Variation:** Centres 5 apart, 30,000 rows (`i_skt01.b5.out`): dwell 1 to 20 serves 86% to 99.8% of rows; dwell 50 serves 27% in one seed of three (first row 21,796); dwell 100 serves 86% to 93% (first row 2,048 or 4,096); dwell 400 never, three seeds of three. So wider separation moves the dwell at which the start is lost from about 100 to about 400 rows, but does not remove it. Two clusters in three dimensions, 30,000 rows: served 97% to 99.8% at dwell 100 and 73% to 97% at dwell 400 (one seed waits until row 8,174): the two-component case is much milder.
- **Mechanism:** Read the design comment at `cluster/gmm.rs:46-84`: condition 3 ("the fit has stopped moving") scores the rows added since the last try under the new and the previous fit and allows a gain of `3 p / n`, on the reasoning that those rows are an out-of-sample draw from the same distribution; with persistent membership the newest rows have another mix. That is the entry's mechanism, and the reason `not_converged` on over 86% of rows is that condition's. `try_start` itself (`:1026-1113`) was not traced line by line.
- **Severity:** High, as filed. Regimes that last hundreds of rows are the ordinary shape of clustered time-ordered data; with three components every output is null for 60,000 rows at the defaults while a batch fit of the first 8,000 rows labels the rest at 99%. The reason names a failure to converge that did not happen.
- **Note:** The entry's "once a regime lasts about 100 rows" depends on the geometry and the number of components: at its separation I get never to 64% at dwell 100 and never from 200; at wider separation the loss comes at 400; with two components the start is late, not lost. A caution for the "independent fit" side: with long dwells a short early window may not have seen every cluster (a scikit-learn fit of the first 2,000 rows at dwell 400 scored 0.53 on one seed of three), so some wait is warranted there; 8,000 rows sufficed in every run. The design comment says a buffer at its bound "is withheld with its own reason"; no such reason appeared in 60,000 rows of any run.

<a id="v-mom-01"></a>
#### MOM-01: confirmed

- **Claim tested:** Default `pca` writes a second component that no data identifies on 7% to 90% of rows of a heavy-tailed panel with one real factor and tied noise, against a stated size near 1%, and withholds the real first component on up to 30% of rows at 200 columns.
- **My run:** `j_mom01.py`, own generator, seeds 8000 to 8002, 8,000 rows, one factor in a random direction (eigenvalues 6, 1, 1, ...), rows multiplied by a common scale so they are multivariate t with the same covariance; default `pca` (two components, `method="svd"`) with `half_life=250` and with no decay; share of rows from 500 on, mean of three seeds (range of pc1). The reference is the construction: the second eigenvalue is tied with all the rest, so pc1 should be written at the gate's stated size, about 1% of rows. On rows where it is not written the reason column reads `not_separated`.

  | columns | rows' law | half-life 250: pc0 written | pc1 written | no decay: pc0 written | pc1 written |
  |---|---|---|---|---|---|
  | 20 | normal | 1.000 | 0.014 (0.000 to 0.029) | 1.000 | 0.001 |
  | 20 | t(8) | 1.000 | 0.011 | 1.000 | 0.015 (0.000 to 0.046) |
  | 20 | t(5) | 1.000 | **0.190** (0.079 to 0.319) | 1.000 | 0.116 (0.000 to 0.347) |
  | 20 | t(4) | 1.000 | **0.254** (0.153 to 0.321) | 0.996 | 0.638 (0.008 to 0.987) |
  | 50 | t(8) | 1.000 | 0.035 | 1.000 | 0.009 |
  | 50 | t(5) | 0.997 | **0.262** (0.232 to 0.293) | 1.000 | 0.034 (0.000 to 0.102) |
  | 50 | t(4) | 0.973 | **0.326** (0.281 to 0.412) | 0.995 | 0.333 (0.000 to 0.984) |
  | 200 | normal | 1.000 | 0.003 | 1.000 | 0.000 |
  | 200 | t(8) | 0.974 | **0.283** (0.200 to 0.385) | 1.000 | 0.610 (0.395 to 1.000) |
  | 200 | t(5) | 0.820 | **0.340** (0.258 to 0.433) | 0.967 | 0.896 (0.813 to 0.973) |
  | 200 | t(4) | 0.749 | **0.390** (0.368 to 0.414) | 0.981 | 0.529 (0.089 to 0.878) |

  The 2.2.0 build and the build of 2026-12-13 give the same figures at 20 and 50 columns.
- **Variation:** (1) A weaker factor (top eigenvalue 3): the same shares for pc1 (0.18 and 0.23 at 20 columns, 0.27 and 0.32 at 50, t(5) and t(4)), and pc0 is then withheld on 4% to 18% of rows at 50 columns. (2) **Heavy tails in independent columns instead of a common row scale** (50 columns): pc1 written on 0.4% (t(8)), 1.2% (t(5)) and 7.7% (t(4)) of rows under the half-life and under 1% without decay. So the defect is specific to rows with a common scale (elliptical tails, which a panel with shared volatility has); independent fat-tailed columns nearly hold the stated size. (3) Gaussian control with eight more seeds (`j_mom01b.py`): pc1 written on 0.0% to 3.0% of rows per seed under the half-life and on 0.0% in all but two of twenty seeds without decay (3.6% and 2.0%); one of my first three seeds at 50 columns without decay had 16.9%. The mean is near 1%, but single streams sit above it for long stretches.
- **Mechanism:** Read `streampca.rs:66-90` (Anderson's ratio for two eigenvalues against `9.21 (1 + kappa)`, with the header's own measured sizes "at a tie" on 200 and 2,000 rows), `:423-436` (`kurtosis_scale`: the kept directions' pooled fourth moment, floored at 1) and the head of `separated` at `:803`. The code is the test the entry describes: a two-eigenvalue reference law applied to the two largest of many tied eigenvalues. I did not derive the entry's `b s² k` lift from one large row; the growth of the false-write share with the number of columns in my table is consistent with it.
- **Severity:** High, as filed. At the defaults, on return-like panels (one dominant factor, common-scale heavy tails), a loading vector and scores are written for a direction that does not exist on a fifth to two fifths of rows under a decay, and on anything from none to all rows without one, with no reason reported on those rows; and at 200 columns the real component is null on 18% to 25% of rows.
- **Note:** The lower end of the title's "7%" is t(5) at 20 columns; at t(8) and 20 to 50 columns the share is 1% to 4%, close to the stated size, so the practical threshold is tails at least as heavy as t(5) or panels of 200 columns. Without decay the share is dominated by the seed (0.000 to 0.987 at 20 columns, t(4)): one early extreme row decides the rest of the stream, which is arguably worse than a steady 30% and is worth stating. The entry's claim that Gaussian rows keep the gate shut "0.0% to 0.8%" is slightly generous (see variation 3).

<a id="v-chg-01"></a>
#### CHG-01: confirmed

- **Claim tested:** `hmm`'s start (a hard nearest-centre partition of the held rows, no transition counts) leaves two regimes that share a mean and differ in spread at chance, for 100,000 rows at `half_life="inf"`.
- **My run:** `k_chg.py chg01`, own generator, seeds 8200 to 8205, two states, 20,000 rows, `n_components=2`, `precision_prior=1e-6`, the rest default, the newest build. `state` is the regime forecast made before the row is read, so both references are scored the same way with my own forward filter: at the true parameters, and at the parameters the `hmmlearn` package's Baum-Welch finds on the first 1,000 rows (the rows the library holds for its own start; best of three initialisations by likelihood). Accuracy over rows 1,000 on, mean of six seeds (worst). No row after the first 1,000 is null, so nothing is withheld and no reason is given.

  | stream | library, `half_life="inf"` | library, `half_life=2000` | true parameters | `hmmlearn` fit of the first 1,000 rows |
  |---|---|---|---|---|
  | equal means, sd 1 against 3, stay 0.99 | **0.538** (0.506) | **0.531** (0.507) | 0.969 | 0.968 (0.966) |
  | equal means, sd 1 against 2, stay 0.97 | **0.518** (0.500) | **0.519** (0.500) | 0.883 | 0.881 (0.877) |
  | same as the first, three features | **0.545** (0.507) | 0.729 (0.635) | 0.977 | 0.976 (0.975) |
  | same as the first, sd 0.01 against 0.03 | **0.538** (0.506) | 0.531 (0.507) | 0.969 | 0.967 (0.965) |
  | means (0,0) and (1.5,−1), sd 1, stay 0.98 | 0.879 (0.858) | 0.896 (0.885) | 0.937 | 0.935 (0.927) |

  Over 100,000 rows (`k_chg.py chg01long`, three seeds, last quarter), first stream: 0.543 (0.528) at `half_life="inf"`, 0.947 at 5,000, 0.963 at 500, against 0.968 at the truth. `k_since.py`: the first stream gives 0.538 and 0.531 under the build of 2026-12-11, the build of 2026-12-13 and the 2.2.0 build too.
- **Variation:** A smaller spread ratio with shorter regimes, three features, and returns-sized units (rows 2 to 4 of the table): at chance in each; the scale does not matter, as it should not for equal means. Where the means differ the gap is six points, as the entry says.
- **Mechanism:** Read `hmm.rs:1888-1927` (`seed`): `seed_centres` on the held rows, then each held row goes whole to the centre nearest in squared Euclidean distance (`state.update(x, 1.0, w)`), and nothing in the loop touches the transition counts. That is the entry's description. I did not check the entry's learned stay probabilities or its statement that a start at the truth stays there.
- **Severity:** High, as filed. Volatility regimes are the standard use of the model; at the defaults the regime column is a coin flip on every row, served without a reason, while an independent Baum-Welch fit of the same 1,000 held rows gives 0.968, the accuracy of the true parameters. With no decay it does not recover in 100,000 rows.
- **Note:** At `half_life=2000` on two features I get 0.531, below the entry's 0.612: at 20,000 rows a 2,000-row half-life does not help at all on my seeds; it takes a half-life of 500, or 100,000 rows at 5,000. The entry's fix (Baum-Welch over the held rows) is supported directly by the `hmmlearn` column.

<a id="v-chg-02"></a>
#### CHG-02: confirmed, larger

- **Claim tested:** `hmm`'s seeding measures distance in raw feature units, so one uninformative feature in a large unit puts the states at chance.
- **My run:** `k_chg.py chg02`, seeds 8200 to 8205, two states, stay 0.98, 20,000 rows; feature `a` has means 0 and 3 (sd 1) and carries the regimes, feature `b` is noise in a unit that varies; settings and scoring as under [CHG-01](MODELS.md#chg-01). Accuracy over rows 1,000 on, mean (worst); nothing is withheld.

  | unit of `b` | library, `half_life="inf"` | library, `half_life=2000` | true parameters |
  |---|---|---|---|
  | 0.001 | 0.965 (0.964) | 0.966 (0.964) | 0.966 |
  | 1 | 0.965 (0.964) | 0.966 (0.964) | 0.966 |
  | **3** | **0.523** (0.504) | **0.521** (0.504) | 0.966 |
  | 10 | 0.524 (0.504) | 0.521 (0.503) | 0.966 |
  | 1,000 | 0.524 (0.504) | 0.521 (0.503) | 0.966 |

  `k_since.py`: 0.524 and 0.521 at unit 1,000, and 0.965 at unit 1, under the builds of 2026-12-11 and 2026-12-13 and the 2.2.0 build.
- **Variation:** Units 3 and 10 are not in the entry: a noise feature whose spread is only **three times** the informative one's is enough to put the states at chance, so the failure does not need mixed units at all, only a noisier column beside the informative one.
- **Mechanism:** Read `hmm.rs:1892-1909`: `let mw = vec![1.0; d]` is passed to `seed_centres`, and the assignment loop sums `(a − b)²` over raw features. Matches the entry. The entry's account of `kmeans` having gained `standardize` was not checked.
- **Severity:** High, as filed. A regime column at chance with nothing reported, at the defaults, whenever a column that does not carry the regimes has three or more times the spread of the one that does.
- **Note:** The third-party reference shares part of this weakness: `hmmlearn`'s default initialisation is also a k-means in raw units, and its fit of the first 1,000 rows scores 0.966 at units 1 and 0.001 but 0.76 to 0.83 on average (worst seed 0.549) at units 3 to 1,000, better than the library only because Baum-Welch iterations sometimes escape the bad start. So the library's defect is the start's metric, as filed, and the entry's second remedy (an EM start "whose likelihood is equivariant") is not sufficient by itself: the EM also has to be started from a partition taken in standardized units. The true-parameter filter and the unit-1 row are the valid references here.

### Part 4

<a id="v-inf-01"></a>
#### INF-01: confirmed

- **Claim tested:** `giacomini_white` with `horizon > 1` at its default `lags = 2 * horizon` has a statistic capped near `n / (lags + 1)`, so at `n = 250`, `horizon = 20` it cannot reject at 5% whatever the loss gap.
- **My run:** `inf01.py` (cells in `inf01a` to `inf01g` `.b5.out`), 200 streams a cell (150 at `n = 1000`), two forecasters of an `h`-step forward sum with independent MA(`h-1`) unit-variance errors, the second with variance `1 + gap`; frames built as two struct columns holding `resid_y`. Reference: my own numpy statistic (instruments `1, d_{t-h}`, Bartlett HAC, uncentred and centred) and `diebold_mariano` at `lags = 2h`. Newest build:

  | n | h | gap | `diebold_mariano`, `lags=2h`, 5% | `giacomini_white` default, 5% | 1% | largest statistic | `n/(L+1)` | my centred statistic, 5% |
  |---|---|---|---|---|---|---|---|---|
  | 250 | 20 | 0 | 0.090 | 0.000 | 0.000 | 5.36 | 6.10 | 0.160 |
  | 250 | 20 | 50 | 0.960 | 0.000 | 0.000 | 5.77 | 6.10 | 0.985 |
  | 250 | 12 | 0 | 0.080 | 0.010 | 0.000 | 7.31 | 10.0 | 0.125 |
  | 250 | 12 | 5 | 0.995 | 0.625 | 0.000 | 9.00 | 10.0 | 0.975 |
  | 250 | 12 | 50 | 1.000 | 0.905 | 0.005 | 9.22 | 10.0 | 0.995 |
  | 250 | 5 | 0 | 0.055 | 0.030 | 0.000 | 9.14 | 22.7 | 0.095 |
  | 250 | 5 | 0.5 | 0.500 | 0.255 | 0.070 | 11.96 | 22.7 | 0.400 |
  | 1000 | 20 | 0 | 0.053 | 0.013 | 0.000 | 8.06 | 24.4 | 0.067 |
  | 1000 | 20 | 0.5 | 0.493 | 0.287 | 0.100 | 13.99 | 24.4 | 0.467 |
  | 250 | 1 | 0 | 0.050 | 0.060 | 0.010 | 11.65 | 250 | 0.060 |

  My uncentred numpy statistic agrees with the library's to 6e-15 relative on every stream, so the library computes exactly the uncentred form. The 2.2.0 build and the build of 2026-12-13 give the same row at `n = 250`, `h = 20`, `gap = 50` (0.000, largest 5.77); the build of 2026-12-11 (default lags 0 there) rejects a true null at 0.75.
- **Variation:** errors sharing half their variance (`gap = 5`, `h = 20`, `n = 250`): 0.000 against 0.915 for `diebold_mariano`. Other gaps and horizons as in the table. The cap is the complete-row count over `L + 1` (230 / 41 = 5.6 here, the test drops `h` rows for the lagged instrument); the largest value seen, 5.77, is a little over it because the lag sums have fewer terms at the edges, and still under the 5% value of 5.99.
- **Mechanism:** `python/rheon/polars/_eval_compare.py:1381` sets `lags = 2 * horizon`; the Notes at `:1338-1343` and `:1354-1357` give `V` from raw products `Z_t Z_{t-l}'`; the p-value at `:1523` is `chi2(q)`. Matches the entry; the bit-level agreement with my uncentred reference settles that no centring happens.
- **Severity:** High, as filed. A default of the test, used as documented for a multi-step target, returns "no difference" on every stream at an ordinary sample size, with a plausible p-value and no warning.
- **Note:** centring alone is not the repair: my centred statistic read against `chi2(2)` rejects a true null at 0.160 (`h = 20`) and 0.125 (`h = 12`) at `n = 250`, so it needs the fixed-b reference too, which the entry does say. The entry's "bounded near `n / (L + 1)`" should use the complete-row count, not the frame's length.

<a id="v-inf-04"></a>
#### INF-04: confirmed

- **Claim tested:** `diebold_mariano` at its default `lags = 0` over-rejects a true null on overlapping `h`-step errors, with no warning and no `horizon` keyword.
- **My run:** `inf01.py` (same streams as above, `gap = 0`), newest build, rejections at a nominal 5%:

  | n | h | `lags=0` (default) | `lags=h-1` | `lags=2h` |
  |---|---|---|---|---|
  | 250 | 1 | 0.045 | 0.045 | 0.050 |
  | 250 | 5 | 0.275 | 0.075 | 0.055 |
  | 250 | 12 | 0.535 | 0.110 | 0.080 |
  | 250 | 20 | 0.605 | 0.115 | 0.090 |
  | 1000 | 20 | 0.553 | 0.067 | 0.053 |

  `inf04w.py`: one default call on a differential whose first autocorrelation is 0.90 raises no warning; the signature has `lags: int = 0` and no `horizon`; `clark_west` likewise.
- **Variation:** `n = 1000`, and three horizons; the over-rejection grows with `h` and does not fall with `n`, as an understated variance should behave.
- **Mechanism:** read the signatures only; the size at `lags = h - 1` and `2h` shows the long-run variance itself is sound once lags are given.
- **Severity:** Medium, as filed. The default is documented and correct for one-step errors; the trap is the missing keyword beside a sibling test that has it.
- **Note:** `clark_west` was not run here. At `lags = 2h` with the default reference my `n = 250`, `h = 20` cell reads 0.090 (binomial standard error 0.015), a little above the entry's 0.052 for the docstring's rule; the design and the lag rule differ.

<a id="v-inf-02"></a>
#### INF-02: confirmed

- **Claim tested:** under any finite `half_life`, `se_coef_hc0` and the specification statistics are null until about 4.32 half-lives into a group, are never served to a shorter group, and start at once without decay.
- **My run:** `inf02.py`, one stream of 20,000 rows (two features in mixed units, noise sd proportional to `|x1|`), `emit_robust_se`, `emit_specification`, `emit_se_coef`, `coef_every=0`; first non-null row, newest build (the 2.2.0 build, another seed: the same rows):

  | `half_life` | `pred` | `se_coef` | `se_coef_hc0` | `breusch_pagan` | 4.32 half-lives |
  |---|---|---|---|---|---|
  | inf | 7 | 6 | 7 | 11 | |
  | 1000 | 8 | 6 | 4,323 | 4,327 | 4,320 |
  | 250 | 8 | 6 | 1,082 | 1,086 | 1,080 |
  | 60 | 8 | 6 | 261 | 265 | 259 |
  | 20 | 8 | 6 | 88 | 92 | 86 |
  | 250, `robust_se_half_life=2000` | 8 | 6 | 1,082 | 1,086 | |
  | 100,000 | 7 | 6 | never in 20,000 rows | never | 432,000 |

  `rls` gives the same onsets; `huber` the same for the specification statistics. Fifty groups of 400 rows: share of rows with `se_coef_hc0` 0.983 at `inf`, 0.455 at a half-life of 50, 0.000 at 100 and at 100,000, while `se_coef` is served on 0.985 of rows in all four. `withheld_reason` does not name the wait.
- **Variation:** `inf02b.py`, 400 undecayed streams of 400 rows with heteroskedastic noise: `se_coef_hc0` over the sampling spread of the slope is 1.13, 1.06, 1.08, 1.01 at rows 40, 80, 160, 399 (coverage 0.955, 0.958, 0.960, 0.945 at a nominal 0.95); the classical `se_coef` is 0.62 to 0.68 of the spread (coverage 0.767 to 0.810). So what the wait withholds is usable from a few dozen rows, and what is shown in its place is the wrong one for such noise.
- **Mechanism:** `crates/rheon-polars/src/checks.rs:10-17` states the rule (ready, and "95% settled on the fit's memory" beside a fit that forgets); the onsets sit 2 to 6 rows after `log2(20)` half-lives. The call site and `sandwich.rs` were not read.
- **Severity:** Medium, as filed. Nothing served is wrong; the cost is outputs withheld for all of a short group at ordinary half-lives, a discontinuity between a very long half-life (never) and none (at once), and no reason reported.
- **Note:** none.

<a id="v-inf-03"></a>
#### INF-03: confirmed

- **Claim tested:** the conformal band at 0.99 under-covers for hundreds to thousands of rows on heavy-tailed residuals at the default `conformal_rate`, and on the first 100 rows on Gaussian ones.
- **My run:** `inf03.py`, 400 streams of 3,000 rows as groups, `ewridge` with one feature, `conformal=[0.5, 0.9, 0.99]`, no decay, newest build. Coverage of the 0.99 band (distance from 0.99 in binomial standard errors; miss rate over the stated 1%):

  | noise | rows 0-100 | 100-500 | 500-1,500 | 1,500-3,000 |
  |---|---|---|---|---|
  | Gaussian | 0.9806 (-18; 1.9x) | 0.9905 | 0.9903 | 0.9899 |
  | t(3), unit variance | 0.9646 (-50; 3.5x) | 0.9802 (-39; 2.0x) | 0.9851 (-31; 1.5x) | 0.9877 (-18; 1.2x) |
  | t(5), unit variance | 0.9703 (-38; 3.0x) | 0.9820 (-32; 1.8x) | 0.9866 (-22; 1.3x) | 0.9888 (-9; 1.1x) |

  The 0.9 band on Gaussian noise: 0.8897 on rows 0-100 (-6.7), at level after. The 0.5 band on t(3): 0.535 on rows 0-100 (+13.7).
- **Variation:** a half-life of 200 on t(3) changes nothing material (0.9655, 0.9794, 0.9850, 0.9874). `conformal_rate=0.2` on t(3) reaches the level by rows 1,500-3,000 (0.9901) and 0.9892 on rows 500-1,500, so the slow approach is the step size, as the entry says. t(5), a milder tail, shows the same shape. Not run: the scale-change recovery, GARCH noise, older builds.
- **Mechanism:** `crates/rheon-core/src/conformal.rs:9-13` is the recursion with a fixed unit-free step and `:54-58` the Gaussian start, as cited. The entry's time constants (`1 / (rate * g)`) were not re-derived; the measured approach on Gaussian noise (at level after 100 rows) is faster than a 692-row constant alone would suggest because the Gaussian start is already close.
- **Severity:** Medium, as filed. The documented guarantee is long-run and holds; the band is materially narrow for a long opening stretch at a tail level on fat-tailed errors, which is the case a 0.99 band is asked for.
- **Note:** none.

<a id="v-skt-02"></a>
#### SKT-02: confirmed

- **Claim tested:** `ewm_profile(stat="quantile")` on a series at a level far from zero returns a profile quantized to steps of about 1.6% of the level, so a seasonal pattern smaller than that collapses to two values.
- **My run:** `skt02.py`, numeric clock in days, `x = base + amp cos(2 pi phase) + sd e`, `closed="left"`, the last day against my exact decayed weighted quantile of each bin's earlier rows; `stat="mean"` beside it against the decayed mean. Identical output under the newest build, 2.2.0 and the build of 2026-12-13.

  | series | level | error / noise sd, median | max | distinct reads in the last day (exact) | `stat="mean"` max error / sd |
  |---|---|---|---|---|---|
  | base 100, amp 0.2, sd 0.05, 24 bins, 96 rows a day, half-life 20 days | 0.5 | 7.18 | 9.58 | 2 (57) | 1.4e-12 |
  | the same draws, base 0 | 0.5 | 0.004 | 0.020 | 35 (57) | 2.2e-15 |
  | base 100 | 0.9 | 7.61 | 9.86 | 2 (49) | |
  | base 4.25, amp 0.03, sd 0.01, 13 bins | 0.5 | 0.87 | 2.66 | 2 (42) | 3.6e-13 |
  | base 1,000, amp 5, sd 1, 12 bins | 0.5 | 0.65 | 3.13 | 2 (32) | 4.5e-13 |
  | base 100, amp 5, sd 1 | 0.5 | 0.14 | 0.40 | 7 (32) | |
  | base 1, amp 0.5, sd 0.2 (ratio scale) | 0.5 | 0.013 | 0.034 | 20 (36) | |

  At base 100 the two values read are 99.4975 and 100.4975 against an exact range of 99.80 to 100.20: the profile reports a pattern of amplitude 1.0 where the true one is 0.4, in a square wave.
- **Variation:** another level (0.9), a yield-like level, a level of 1,000, a pattern larger than the bucket step and a ratio-scale series. The defect scales as the entry says: it is the ratio of the bucket step (level times 1.57%) to the pattern and the noise; where the pattern is several steps wide the error falls under half a noise sd, and near zero it vanishes.
- **Mechanism:** `crates/rheon-polars/src/windows/profile.rs:546, 574, 589, 616, 818, 1182, 1190` all pass `QuantileCenter::default()`, and `windows.rs:943-947` makes that `Fixed(0.0)`; `ewm_profile` has no `center` keyword (signature read). Matches.
- **Severity:** High, as filed. An ordinary use the docstring itself names (a time-of-day profile, composed as `x - profile`) on any level series gives a two-valued output with no setting to avoid it and no notice; the docstring's "within 0.78%" is true of the value and hides that this is many spreads.
- **Note:** the quantile profile of a series near zero (returns, residuals, spreads) and of a ratio-scale series with a wide pattern is sound; the entry's title would be more exact as "of a level far from zero".

<a id="v-skt-04"></a>
#### SKT-04: confirmed

- **Claim tested:** the `ddsketch` model at its defaults reads quantiles of a price or yield level in steps of about 1.6% of the level, so every level of a tightly ranged price reads one value, with or without a hard window, while its docstring lists prices among its uses.
- **My run:** `skt04.py`, 40,000 rows, read at the last row against numpy's exact quantile (`inverted_cdf`) of the rows before it (of the last 2,000 for the window), seven levels 0.01 to 0.99; the newest build and 2.2.0 give identical output.

  | series | spec | distinct reads of 7 | max error / sd | max rank error |
  |---|---|---|---|---|
  | `round((100 + 0.1 e) * 64) / 64` | `ddsketch` defaults | 1 (all 99.6368; exact 99.766 to 100.234) | 5.95 | 0.990 |
  | | `ddsketch(window_rows=2000)` | 1 | 5.89 | 0.990 |
  | | `tdigest` defaults | 7 | 0.06 | 0.030 |
  | `4.25 + 0.03 e` | `ddsketch` defaults | 3 | 0.89 | 0.342 |
  | | `ddsketch(window_rows=2000)` | 3 | 0.87 | 0.328 |
  | | `tdigest` defaults | 7 | 0.02 | 0.001 |
  | random walk near 50 in cents | `ddsketch` defaults | 5 | 0.57 | 0.154 |
  | | `ddsketch(window_rows=2000)` | 1 | 2.82 | 0.853 |
  | lognormal, sigma 0.8 | `ddsketch` defaults | 7 | 0.01 | 0.003 |
  | | `ddsketch(window_rows=2000)` | 7 | 0.03 | 0.004 |

  `skt04b.py`: `tdigest` refuses `window_rows` and `window_size` ("takes no parameter"), so the hard-window quantile of a level has only this model.
- **Variation:** `relative_accuracy=1e-4` (not a default) repairs the three level series: 7 distinct reads, errors 0.01 to 0.09 sd, rank error 0.003 to 0.041. On the lognormal series the same setting leaves `q0.05` null on 11,762 of 40,000 rows with `withheld_reason = level_collapsed` (the sketch merges its smallest buckets at the default `max_state_bytes`), so it is a workaround for a narrow-ranged level only, and a reported one.
- **Mechanism:** `python/rheon/_spec_ddsketch.py:34-38` reads "positive-scale quantities (latencies, sizes, prices, or losses)"; the signature has no `center`. The Rust store was not read.
- **Severity:** Medium, as filed. The model keeps its stated contract (relative accuracy of the value); the fault is the recommendation and the missing anchor, and the output it produces on a price is flat and plainly wrong to anyone who looks, with `tdigest` (no window) or a tighter `relative_accuracy` as ways out.
- **Note:** the entry does not mention that a tighter `relative_accuracy` removes the effect on a level; that should sit beside its "better answer", with the state cost. Its yield figures (1.4 to 1.65 sd) are for a noise sd of 0.02 with a slow cycle; my stationary yield with sd 0.03 gives 0.9, the same mechanism at a different ratio of step to spread.

<a id="v-skt-06"></a>
#### SKT-06: confirmed

- **Claim tested:** on data with a gap, `tdigest` at the default compression has a rank error near 0.026 for levels just past the gap, against a documented 2.0e-3, and reads values inside the gap.
- **My run:** `skt06.py`, newest build, no decay, 8 seeds, read at the last row, rank error against the sorted rows before it.

  | data | level | exact | reads, compression 100 | worst rank error | reads inside the empty gap |
  |---|---|---|---|---|---|
  | standard normal, 100,000 rows | 0.01 to 0.99 | | | 0.0008 | |
  | 22.5% at `4.25 + 0.02 e`, rest at `104 + 0.02 e`, 100,000 rows | 0.22 | 4.297 | 4.289 to 22.89 | 0.0059 | 6 of 8 |
  | | 0.23 | 103.95 | 54.89 to 75.93 | 0.0080 | 8 of 8 |
  | | 0.24 | 103.96 | 102.43 to 103.55 | 0.0180 | 8 of 8 |
  | | 0.25 | 103.96 | 103.55 to 103.81 | 0.0280 | 8 of 8 |
  | | 0.50 | 103.99 | 103.992 to 103.993 | 0.0007 | 0 of 8 |

  At compression 200: 0.0164 at level 0.24, 0.0008 at 0.25. Poisson(3) counts: `q0.9` reads 5.013 and `q0.99` 7.747, where the exact quantiles are 5 and 8.
- **Variation:** another mixture (60% at 10, 40% at 12, sd 0.05, 30,000 rows): worst rank error 0.021 at level 0.58 and 0.020 at 0.62, reads inside the gap at 0.59 and 0.61 on 4 and 7 of 8 seeds. A level shift at row 30,000 under `half_life=5000` (unit weights): at row 40,673 `q0.25` reads 100.88 while every row is near 4.25 or 104 and the exact decayed quantile is in the upper level; rank error 0.025, 6.9 times the rank's standard error at the Kish size of 14,427.
- **Mechanism:** not read in the Rust; the pattern (error bounded by about one centroid's share, `(2 pi / compression) sqrt(q (1 - q))` = 0.026 at 0.25, and halved by doubling the compression) is the standard behaviour of a t-digest that interpolates between centroid means.
- **Severity:** Low to Medium; I would file it as Low. The docstring's figures are stated as benchmarks on four named continuous distributions, the effect is confined to levels within about one centroid's share (0.03) of a gap's rank, and it is the known property of the method rather than a defect of this implementation. What deserves the repair is the wording "bounded under 3.8e-3" and "at most 7.1e-3", which read as guarantees.
- **Note:** the rank error understates what a user sees: at level 0.23 the rank error is 0.008 but the value read is 55 to 76 where the exact quantile is 103.95 and no row lies between 4.4 and 103.9. The entry's "seven times larger" compares with the 3.8e-3 bound; against the documented maximum of 2.0e-3 it is 14 times.

<a id="v-sta-06"></a>
#### STA-06: confirmed

- **Claim tested:** every 2.2.0 state loads in the newest build, but for some kinds the continued run differs from 2.2.0's own continuation by far more than the continuation record's stated bounds (`sgd`, `pa`, `krls`, `quantile`), by a non-zero amount for `rls` where the record says to the bit, and matches neither build's own run for hundreds to thousands of rows.
- **My run:** `sta06.py save` under the 2.2.0 build and `sta06.py load` under the newest (`sta06.load.b5.out`, `sta06v.load.b5.out`). Seven kinds (`sgd`, `pa`, `krls`, `quantile`, `rls`, `glm`, `ewridge`), my own stream of 2,400 rows (three interleaved groups, bursty clock with long gaps, three features in mixed units, heavy-tailed noise, a Poisson count for `glm`), three configurations: minimal (defaults, unit weights), weights only (lognormal(0, 1) with 5% zeros), and hard (the weights, `clock`, `gap_cap=60`, `half_life=300`, `embargo=2.5`, `group`, `min_weight=10`); states saved after 41 and after 900 rows. All 68 states load. `pred` of the loaded run against (a) the 2.2.0 build's own continuation, in sd of that build's errors and in the record's unit `|d| / (1 + |frozen|)`, and against (b) the newest build's own full run:

  | kind, configuration, cut | (a) max, sd | (a) median, sd | (a) max, record's unit | record's bound | times the bound | (b) max, sd | (b) last row past 1e-3 sd, of rows |
  |---|---|---|---|---|---|---|---|
  | `pa` hard, 41 | 3.19 | 0.086 | 1.39 | 0.1 | 14 | 0.38 | 1,162 of 2,359 |
  | `pa` hard, 900 | 3.14 | 0.077 | 1.24 | 0.1 | 12 | 0.51 | 1,500 of 1,500 |
  | `krls` hard, 41 | 0.29 | 0.031 | 0.357 | 3e-2 | 12 | 0 | none |
  | `krls` hard, 900 | 0.29 | 0.026 | 0.355 | 3e-2 | 12 | 0.14 | 1,378 of 1,500 |
  | `quantile` minimal, 41 | 0.21 | 0.0015 | 0.277 | 3.2e-2 | 9 | 0.093 | 2,359 of 2,359 |
  | `quantile` minimal, 900 | 0.011 | 0.0019 | 0.0145 | 3.2e-2 | inside | 0.022 | 1,500 of 1,500 |
  | `quantile` hard, 41 | 0.78 | 0.036 | 0.908 | 3.2e-2 | 28 | 0.70 | 1,599 of 2,359 |
  | `quantile` hard, 900 | 0.59 | 0.035 | 0.516 | 3.2e-2 | 16 | 0.39 | 1,426 of 1,500 |
  | `sgd` hard (default schedule), 41 and 900 | 0.022, 0.019 | 0.0006, 0.0004 | 0.012, 0.006 | 3.2e-2 | inside | 0.040, 0.003 | 319, 698 |
  | `sgd` hard, `schedule="constant"`, 41 and 900 | 1.97, 2.00 | 0.051, 0.040 | 0.83, 0.83 | 3.2e-2 | 26 | 0.26, 0.23 | 1,838, 1,489 |
  | `sgd` hard, `learning_rate=0.05`, 41 and 900 | 3.40, 3.03 | 0.093, 0.076 | 1.42, 1.41 | 3.2e-2 | 44 | 0.43, 0.39 | 1,557, 1,500 |
  | `sgd` hard, `schedule="inv_scaling"`, 41 and 900 | 0.42, 0.21 | 0.023, 0.007 | 0.21, 0.088 | 3.2e-2 | 7, 3 | 0.083, 0.72 | 2,358, 1,500 |
  | `rls` hard, 41 | 0.026 | 4e-5 | 0.024 | "to the bit" | | 0.034 | 285 of 2,359 |
  | `rls` hard, 900 | 0 | 0 | 0 | "to the bit" | holds | 9e-4 | none |
  | `rls` weights only, 41 and 900 | 0.0045, 0.0005 | 3e-4, 8e-5 | 0.005, 0.0006 | "to the bit" | | 0.013, 0.0017 | 194, 397 |
  | `glm` hard, 41 and 900 | 0.43, 0.46 | 0.0075 | 0.101, 0.101 | 0.099 | 1.02 | 0.56, 0.027 | 495, 781 |
  | `ewridge`, every configuration and cut | 0 | 0 | 0 | | to the bit | 0 | none |

  `krls`, `rls` and `ewridge` at the minimal configuration continue to the bit; `glm` hard serves 8 and 1 predictions in one run that are null in the other. Out-of-sample RMSE over the continued rows (2.2.0's own / loaded / newest's own) stays within 2%: `pa` hard, 900: 2.588 / 2.555 / 2.545; `quantile` hard, 900: 2.095 / 2.100 / 2.097 (the mixture worse than both).
- **Variation:** the same weights multiplied by 50 (a volume-like scale), hard configuration: `pa` 3.09 and 2.71 in the record's unit (31 and 27 times its bound; up to 5.6 sd), `krls` 1.91 and 2.09 (64 and 70 times; 3.0 sd); and here the loaded run is measurably worse than the newest build's own for the whole remaining stream: `pa` cut 900 RMSE 2.660 (2.2.0) / 2.630 (loaded) / 2.545 (newest), differing from the newest's own run on 1,500 of 1,500 rows by up to 4.9 sd; `krls` cut 900 2.451 / 2.289 / 2.234. Without `embargo` the hard rows are the same to the second figure, so the embargo is not the cause. Saved 41 rows in, `krls` continues exactly as the newest build's own run in every configuration (column (b) is 0), as the entry says.
- **Mechanism:** read the record's entry for the row-unit change (a state without the new fields "loads with every mean at 1"), which predicts exactly this: the further the stream's mean weight is from 1, the larger the jump at the load, which the times-50 run shows. The loaders in Rust were not read.
- **Severity:** Medium, as filed. Nothing fails and accuracy is within a few percent, but the record's bounds are measured on fixtures with weights near 1 and are exceeded by one to two orders on ordinary weights, and a mid-stream upgrade yields a run neither version produces.
- **Note:** two corrections of size. (1) `sgd` at its default schedule on my stream stays inside the record's bound (0.012 against 3.2e-2); the entry's 13 to 42 times for `sgd` needs a non-default `schedule="constant"` or a set `learning_rate` here (26 and 44 times), so the entry should say which `sgd` settings its hard configuration used. (2) `rls` moves by 0.024 in the record's unit at the early cut on my stream, not 0.34, and is to the bit at the late cut; "to the bit" is still wrong for a state saved early with unequal weights. The count "nine of 49 kinds" was not checked (seven kinds run). The entry understates one thing: the size scales with the weights' mean, so weights in natural units (volumes, notional) make the loaded run worse than a fresh one for thousands of rows.

<a id="v-sta-02"></a>
#### STA-02: confirmed

- **Claim tested:** an `ewm_moments` bank with `label_clock` and a clock `window_size` writes states that the same build refuses to load as damaged.
- **My run:** `sta02.py`, `terms={"var": {"x0": 2}}`, `clock`, `gap_cap=50`, `half_life=200`, exponential inter-arrival times of mean 1, labels delayed by an exponential time of mean 4, 3,000 rows, a save after every 10 rows and each save offered to `ModelBank.load` of the same build. Identical counts under the newest build, 2.2.0 and the build of 2026-12-13:

  | settings | saves refused at load |
  |---|---|
  | `label_clock`, `window_size=120` (two seeds) | 141 of 300 and 141 of 300 (first after rows 160 and 120) |
  | `label_clock`, `window_size=400`, mean delay 1, a save every 25 rows | 24 of 120 (first after row 475) |
  | `window_size=120` only | 0 of 300 |
  | `label_clock` only | 0 of 300 |
  | `label_clock`, `window_rows=100` | 0 of 300 |

  The refusal: `state file: spec "m": ewm_moments: it is damaged, since its running sums have the wrong shape. Load an undamaged copy of the state file, or rebuild it from its input.`
- **Variation:** a wider window with shorter delays (fewer late inserts) still loses a fifth of the saves; a row-count window with `label_clock` loses none, so the defect is specific to the clock window's late-label insert.
- **Mechanism:** `crates/rheon-core/src/ewm_moments.rs:1554` sets `r.flip = r.first` after inserting a late label's row; the load's shape check at `:1298` requires `r.flip % block_rows() == 0`; `:2112-2121` turns a failed shape check into the "damaged" refusal. Matches the entry: the live state is legal for the writer and illegal for the reader.
- **Severity:** Medium, as filed; I would not argue with High. It needs two non-default options on one model, and it fails loudly, but about half of the saves of an ordinary delayed-label stream cannot be loaded by the build that wrote them, in a released version, and the message blames the file.
- **Note:** the entry's export of `first` and `flip` from the state was not repeated; the counts and the code agree with it.

<a id="v-mom-03"></a>
#### MOM-03: confirmed

- **Claim tested:** `ew_cov`'s default `min_weight = len(features) + 1` withholds every statistic on every row once the half-life is under about a third of the column count.
- **My run:** `mom03.py`, columns in mixed scales with one common factor, `stats=["mean", "var"]`, everything else default, 3,000 rows (1,500 at 200 and 500 columns); share of rows whose `var` is null, newest build:

  | columns | half-life | Kish ceiling `2.885 * half_life` | default floor | rows null | mean `var` / truth past row 500 |
  |---|---|---|---|---|---|
  | 5 | 2 | 5.8 | 6 | 1.000 | |
  | 5 | 5 | 14.4 | 6 | 0.002 | 0.967 |
  | 10 | 2 | 5.8 | 11 | 1.000 | |
  | 10 | 4 | 11.5 | 11 | 0.007 | 1.025 |
  | 30 | 10 | 28.8 | 31 | 1.000 | |
  | 30 | 12 | 34.6 | 31 | 0.017 | 0.987 |
  | 60 | 20 | 57.7 | 61 | 1.000 | |
  | 100 | 30 | 86.5 | 101 | 1.000 | |
  | 100 | 36 | 103.9 | 101 | 0.074 | 1.010 |
  | 200 | 60 | 173 | 201 | 1.000 | |
  | 500 | 120 | 346 | 501 | 1.000 | |
  | 100 | 30, `min_weight=2` | | 2 | 0.001 | 1.007 |
  | 60 | 20, `min_weight=2` | | 2 | 0.001 | 0.975 |

  Every withheld row carries `withheld_reason = below_min_weight`, and each all-null case raises one readiness warning ("min_weight = 101 has not been met on any row for the last half-life ..."). The build of 2026-12-13 withholds more: every row also at 10 columns / half-life 4, 30 / 12, 100 / 36 and 100 / 60, which fits the entry's account that the floor used to be compared with the weight sum (about `1.44 * half_life`).
- **Variation:** column counts from 5 to 500 and half-lives either side of the boundary: the switch from all rows to almost none falls exactly where `2.885 * half_life` crosses `columns + 1`, that is at a half-life of about 0.35 of the column count. With the floor set to 2 the same streams serve 99.9% of rows with the variance within 2.5% of the truth.
- **Mechanism:** the docstring at `python/rheon/_spec.py:2911` states the default; the Rust comparison was not read. The boundary measured is the one the entry derives.
- **Severity:** Medium, as filed. Categorical and at a default on a common shape (many assets, a short memory), but named by a reason on every row and by a warning that states the cure.
- **Note:** none; "about a third" is 0.35.

<a id="v-glx-02"></a>
#### GLX-02: confirmed

- **Claim tested:** after one count of 1,000 times its mean, the default Poisson `glm` (uncapped step under the default refit) is off by more than the decayed maximum-likelihood fit for the next thousand rows, about a third of them by more than a factor e, with `se_eta` at a few hundredths; `max_step=1.0` removes most of it at no cost on clean rows.
- **My run:** `glx02.py <multiple>`, 6 streams of 3,600 rows (three standard-normal features, intercept 0.4, `half_life=400` on rows, defaults otherwise), row 1,800's count set to the multiple of its own mean; rows 1,801 to 2,800, every tenth; `log(pred / true mean)`; reference: the truth, and statsmodels' Poisson `GLM` with `freq_weights = 0.5 ** (age / half_life)` refitted at each read row. Newest build, median over streams (largest):

  | target at the spike | fit | rms log error | share off by more than 1 | median `se_eta` | mean `(error / se_eta)^2` | worst row |
  |---|---|---|---|---|---|---|
  | 1,000 x | default | 1.158 (1.274) | 0.370 (0.440) | 0.035 | 1,526 | 4.01 |
  | | `max_step=1.0` | 0.480 (0.661) | 0.040 (0.100) | 0.035 | 271 | 1.88 |
  | | decayed maximum likelihood | 0.695 (0.867) | 0.125 (0.240) | | | 2.31 |
  | 300 x | default | 0.383 (0.494) | 0.005 (0.050) | 0.041 | 106 | 1.45 |
  | | `max_step=1.0` | 0.365 (0.395) | 0.000 (0.030) | 0.040 | 98 | 1.31 |
  | | decayed maximum likelihood | 0.300 (0.381) | 0.000 (0.010) | | | 1.00 |

  Every row is served in all runs. On the clean rows 800 to 1,800 the rms log error is 0.0656 with and without the cap.
- **Variation:** another half-life (400 against the entry's 500), other seeds and intercept, and 300 x: at 300 x the default is only 0.08 worse than the decayed fit and the cap gains little, so the overshoot is a matter of counts several hundred times their mean and up. The older builds were not run.
- **Mechanism:** `crates/rheon-core/src/glm/cfg.rs:5-10`: `default_glm_max_step` returns infinity wherever a refit runs and 1 otherwise; the docstring says the same and offers `max_step=1.0` "beside a refit" for "single-outlier influence on extreme targets". Matches.
- **Severity:** Medium, as filed, toward the low end: it takes a single count some hundreds of times its mean (a unit or feed error rather than a burst), the cure is a documented keyword, and the maximum-likelihood fit the model follows is itself off by 0.7. The part that stands whatever the cap is the error bar: `se_eta` of 0.035 on rows that are off by 0.5 to 4, with the cap too (ratio squared 271).
- **Note:** the entry's "at no measured cost" matches my clean rows. Its title could say that the capped fit, too, serves these rows with an error bar a factor 16 too small; the gate's blindness to the row is the wider defect.

<a id="v-spd-01"></a>
#### SPD-01: confirmed

- **Claim tested:** `glm` and `expectile` at their default `solve_every` cost tens of times `ewridge` a row at 100 features, growing far faster than `ewridge` in the feature count, and `solve_every=25` recovers most of it.
- **My run:** `spd.py glm 20` and `spd.py glm 100`, newest build; process CPU time, one thread, minimum of five fresh banks; `half_life=500` on rows, features in mixed scales; the first 6,000 rows untimed, then 6,000 (20 features) or 3,000 (100 features) timed. Ratio to `ewridge` on the same rows (my `ewridge`: 1.5 and 7.9 microseconds a row):

  | model | 20 features | 100 features | growth 20 to 100, as an exponent |
  |---|---|---|---|
  | `ewridge` | 1 | 1 | 1.0 |
  | `glm` Poisson, default | 4.4 | 59.7 | 2.7 |
  | `glm` Poisson, `solve_every=25` | 1.9 | 15.4 (4.7 once its start is over, see [GLX-04](MODELS.md#glx-04)) | |
  | `glm` binomial, default | 4.9 | 43.4 | 2.4 |
  | `glm` binomial, `solve_every=25` | 2.4 | 4.0 | 1.4 |
  | `expectile` 0.9, default | 3.2 | 21.0 | 2.2 |
  | `expectile` 0.9, `solve_every=25` | 1.1 | 3.1 | 1.7 |

  In absolute terms at 100 features: 474, 344 and 167 microseconds a row for the three defaults.
- **Variation:** a different half-life (500), regular row clock and data from the entry's; two feature counts. The ratios at 100 features (21 to 60) bracket the entry's 26 to 64; at 20 features mine are about half the entry's (4.4 against 9.2 for the Poisson) because my `ewridge` row at 20 features is slower (1.5 against 0.84 microseconds; a chunked call's fixed cost shows at that size).
- **Mechanism:** `python/rheon/_spec_glm.py:168-174` and `_spec_expectile.py:102-106` both read "Defaults to every row"; `crates/rheon-polars/src/spec.rs:3586-3597` gives `ewridge` the weight-share cadence under a finite half-life. Matches. The accuracy comparison of the spaced schedule (`glm_cadence.py` in the entry) was not repeated.
- **Severity:** Medium, as filed. A default several to tens of times dearer than the option beside it, growing as about the 2.5th power of the features; no output is wrong.
- **Note:** none on substance. The claim that the spaced schedule predicts as well is the entry's own measurement and is not verified here.

<a id="v-glx-04"></a>
#### GLX-04: confirmed

- **Claim tested:** the default `glm` at 100 features costs about thirteen times its own `solve_every=25` cadence and tens of times `ewridge`, and during the start the batched cadence costs as much as the default.
- **My run:** `spd2.py`, Poisson, 100 features, `half_life=500`, CPU microseconds a row by stretch of 3,000 rows, minimum of 3 (2 for the default), newest build:

  | rows | 0-3k | 3-6k | 6-9k | 9-12k | 12-15k |
  |---|---|---|---|---|---|
  | default | 382 | 440 | 346 | 324 | 340 |
  | `solve_every=25` | 521 | 495 | 103 | 36.9 | 37.3 |

  Past row 9,000 the default costs 8.8 to 9.1 times the batched cadence and (with `ewridge` at 7.9 from `spd.py`) 41 to 43 times `ewridge`; the batched cadence itself is 4.7 times `ewridge`. Over the first 6,000 rows the batched cadence is no cheaper than the default (it is 13% to 36% dearer here).
- **Variation:** binomial at 100 features (`spd.py`): default 344, `solve_every=25` 31.5, a ratio of 10.9; at 20 features the ratio is 2.0 to 2.4.
- **Mechanism:** the keyword's docstring ("Defaults to every row") read; the solve itself not read, as in the entry.
- **Severity:** Medium, as filed.
- **Note:** my ratio to the batched cadence is 9 to 11, against the entry's 13, and to `ewridge` 41 to 60 against 30: the same finding within the spread of machine and stream. One addition: the start lasts longer than the entry's window suggests on my stream (rows 6,000 to 9,000 still average 103), so at 100 features and this half-life roughly the first 7,000 rows pay the full price whatever `solve_every` says.

<a id="v-spd-02"></a>
#### SPD-02: confirmed

- **Claim tested:** `ewridge` with a hard window and `half_life=inf` solves on every row and keeps a snapshot of the sums per row: tens of times the decayed fit's cost a row and about 170 MB for one group at 100 features and a 2,000-row window.
- **My run:** `spd.py win 100` and `spd.py win 20`, newest build, unit-step clock, 3,000 rows untimed then 2,000 timed, CPU time on one thread, minimum of five; ratio to `ewridge(half_life=1000)` on the same rows; state from `total_bytes()`:

  | `ewridge` | 20 features: ratio | state | 100 features: ratio | state |
  |---|---|---|---|---|
  | half-life 1,000 | 1 (0.9 us) | 6.5 KB | 1 (5.7 us) | 102.5 KB |
  | half-life `inf`, no window | 3.3 | 6.5 KB | 6.5 | 102.5 KB |
  | `window_size=2000`, half-life `inf` | 8.0 | 8.7 MB | 25.1 (143 us) | 170.1 MB |
  | `window_size=2000`, half-life 1,000 | 2.4 | 8.6 MB | 5.6 | 170.0 MB |
  | `window_size=500`, half-life `inf` | 7.5 | 2.2 MB | 27.1 | 42.6 MB |

  A window without `half_life` is refused, the message itself proposing `float("inf")` "to weigh every row in the hard window alike".
- **Variation:** a 500-unit window: the state falls in proportion (42.6 MB, 85 KB a row held) and the row cost does not, so the cost is the per-row solve and the memory is one k-by-k snapshot per held row, as the entry says. The 256 MiB refusal at a longer window was not run.
- **Mechanism:** `crates/rheon-polars/src/spec.rs:3599-3609`: `solve_every_default` is 0 (every row) under `lam` or an infinite half-life. Matches. The snapshot ring was inferred from the bytes (85 KB a row at 100 features is 8 bytes times roughly 100 squared), not read.
- **Severity:** Medium, as filed. The plain rolling-window regression is the spelling the refusal itself recommends, and it is the dearest and by three orders the largest form.
- **Note:** my absolute figure is 143 microseconds a row against the entry's 231; the ratio to the decayed fit is 25 against 28.5. The state size reproduces to 1%.

<a id="v-hfq-01"></a>
#### HFQ-01: confirmed

- **Claim tested:** on a jump-free session whose volatility is highest at the open and close, a day's `bns` has a positive mean of 0.15 to 0.32 at 39 and 78 returns a day and over-rejects at its upper tail, because `W / (W - 1)` restores an average return's variance where half of each edge return's is missing.
- **My run:** `hfq01.py`, Gaussian returns, deterministic volatility `1 + (ratio - 1) * 4 * (x - 0.5)^2`, one `group` per day, `half_life=inf`, `bns` read on an added closing row so that it covers all of the day's returns (the field reads strictly prior rows); 5,000 days (1,500 at 390 returns). Reference: N(0, 1) under no jumps; my numpy copy of the documented formula (agrees with the library to 2e-14 on every day); and the same statistic with `rv - (r_1^2 + r_W^2) / 2` and no factor. Newest build:

  | edge sd / midday sd | returns a day | library: mean (se), P(z > 1.645), P(z > 2.326) | half-edge form |
  |---|---|---|---|
  | 1 | 78 | +0.027 (0.014), 0.059, 0.015 | +0.025, 0.059, 0.014 |
  | 2 | 39 | +0.232 (0.015), 0.103, 0.037 | +0.034, 0.071, 0.023 |
  | 2 | 78 | +0.172 (0.015), 0.089, 0.026 | +0.019, 0.064, 0.018 |
  | 2 | 390 | +0.091 (0.026), 0.069, 0.017 | +0.023, 0.062, 0.016 |
  | 3 | 39 | +0.303 (0.016), 0.122, 0.047 | +0.005, 0.069, 0.024 |
  | 3 | 78 | +0.246 (0.015), 0.102, 0.037 | +0.019, 0.070, 0.021 |
  | 3 | 390 | +0.094 (0.026), 0.067, 0.022 | -0.011, 0.053, 0.015 |
  | 2.5 | 26 | +0.334 (0.016), 0.127, 0.049 | +0.035, 0.071, 0.023 |

- **Variation:** 26 returns a day (15-minute bars): the largest bias, +0.33. Volatility high at the open only (exponential decay from 3 to 1, 78 returns): +0.247, 0.113, 0.049. The inverted shape (low at both edges, 78 returns): -0.103, so the sign follows the edges' variance against the average, which is the entry's mechanism and not a general upward bias. Older builds were not run.
- **Mechanism:** `crates/rheon-core/src/realized/series.rs:488-492` scales the bipower sum by `nw / pw` and `:498-502` forms `sqrt(n) (1 - bv / rv) / sqrt(theta max(1, tq / bv^2))`. Matches, and the agreement with my formula to rounding shows the library computes exactly the documented statistic.
- **Severity:** Medium, as filed. A test that rejects 9% to 13% of jump-free days at its 5% level on the intraday pattern every equity or futures session has is a diagnostic misstating its size; it is a property of the documented formula, shared with the literature's version of the correction.
- **Note:** even the half-edge form leaves 6% to 7% at the 5% level (and the flat session reads 5.9%), so the edge term explains the mean and about half of the excess rejections; the rest is the ratio statistic's skew at these sample sizes.

## The lead's checks

Three scripts the lead wrote without the reviewers' scripts, each run under the newest build (`bf97942`) and the 2.2.0 build, and the first also under the build of 2026-12-13. They cover thirteen of the findings counted High. Each script is printed in full, then what it printed under the newest build, then the lines that differ under the other builds.

### `lead_units_clock.py`

Covers [SLV-01](MODELS.md#slv-01), [FLT-01](MODELS.md#flt-01), [ROB-01](MODELS.md#rob-01) and [ROB-02](MODELS.md#rob-02).

```python
"""Lead's checks, part 1: three defaults that give wrong numbers without a word.
(a) rls on small-unit features; (b) holt with a trend on an uneven clock;
(c) the 0.99 quantile under a half-life, early rows and steady state."""
import sys, numpy as np, polars as pl
from rheon import polars as rp
import rheon
print("rheon", rheon.__version__, "schema", rheon.schema_version() if callable(rheon.schema_version) else rheon.schema_version)

def run(spec, df):
    return rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")

# (a) rls and ewridge at the defaults, features in units of 1e-3, noise comparable to signal
print("\n(a) rls against ewridge, half_life=inf, y = 0.8 z1 - 0.5 z2 + e, features fed as z * unit")
for unit in (1.0, 1e-2, 1e-3, 1e-4):
    res = {}
    for seed in range(5):
        rng = np.random.default_rng(100 + seed); n = 20000
        z = rng.standard_normal((n, 2)); y = 0.8 * z[:, 0] - 0.5 * z[:, 1] + rng.standard_normal(n)
        df = pl.DataFrame({"x1": z[:, 0] * unit, "x2": z[:, 1] * unit, "y": y})
        best = np.mean((y[10000:] - (0.8 * z[10000:, 0] - 0.5 * z[10000:, 1])) ** 2)
        for name in ("rls", "ewridge"):
            out = run(getattr(rp.spec, name)("m", targets=["y"], features=["x1", "x2"], half_life=float("inf")), df)
            p = out["pred_y"].to_numpy().astype(float)
            res.setdefault(name, []).append((np.nanmean((y[10000:] - p[10000:]) ** 2) / best, np.isnan(p).mean()))
    print(f"  unit {unit:g}: " + "  ".join(f"{k}: mse/best {np.mean([a for a,b in v]):.3f}, null {np.mean([b for a,b in v]):.4f}" for k, v in res.items()))

# (b) holt with a trend: level 10 + noise, no trend in the data; even clock against Poisson arrivals
print("\n(b) holt, y = 10 + e (no trend), half_life = 50 clock units")
for clock in ("even", "poisson", "poisson rounded to 0.01"):
    out_tr, out_no = [], []
    for seed in range(5):
        rng = np.random.default_rng(200 + seed); n = 20000
        if clock == "even": t = np.arange(n, dtype=float)
        else:
            t = np.cumsum(rng.exponential(1.0, n))
            if clock.endswith("0.01"): t = np.round(t, 2)
        y = 10 + rng.standard_normal(n)
        df = pl.DataFrame({"t": t, "y": y})
        for tr, acc in ((True, out_tr), (False, out_no)):
            try:
                out = run(rp.spec.holt("m", targets=["y"], clock="t", half_life=50.0, gap_cap=1e9, trend=tr), df)
                p = out["pred_y"].to_numpy().astype(float)
                acc.append(np.sqrt(np.nanmean((y[2000:] - p[2000:]) ** 2)))
            except Exception as e:
                acc.append(float("nan")); print("   error:", str(e)[:140])
    print(f"  {clock:26s} rmse with trend (default): {np.array2string(np.array(out_tr), precision=3)}   without: {np.mean(out_no):.3f}")

# (c) quantile 0.99, 3 features, Gaussian noise: share of rows above the served line
print("\n(c) quantile(0.99): share of targets above the line (nominal 0.0100)")
def breach(hl, n=40000, seeds=4):
    early, late = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(300 + seed)
        x = rng.standard_normal((n, 3)); y = x @ np.array([0.5, -0.3, 0.2]) + rng.standard_normal(n)
        df = pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "y": y})
        kw = {} if hl is None else {"half_life": hl}
        out = run(rp.spec.quantile("m", targets=["y"], features=["x1", "x2", "x3"], quantile=0.99, **kw), df)
        p = out["pred_y"].to_numpy().astype(float); ok = ~np.isnan(p)
        e = (y > p) & ok
        early.append(e[80:400].sum() / ok[80:400].sum()); late.append(e[5000:].sum() / ok[5000:].sum())
    return np.mean(early), np.mean(late)
for hl in (None, 500.0, 100.0, 50.0):
    try:
        a, b = breach(hl); print(f"  half_life {hl}: rows 80-399 {a:.4f}   rows 5000+ {b:.4f}")
    except Exception as ex:
        print(f"  half_life {hl}: error {str(ex)[:160]}")
```

Under the newest build:

```
rheon 2.2.0 schema 76

(a) rls against ewridge, half_life=inf, y = 0.8 z1 - 0.5 z2 + e, features fed as z * unit
  unit 1: rls: mse/best 1.000, null 0.0003  ewridge: mse/best 1.000, null 0.0003
  unit 0.01: rls: mse/best 1.150, null 0.0003  ewridge: mse/best 1.000, null 0.0003
  unit 0.001: rls: mse/best 1.872, null 0.0003  ewridge: mse/best 1.000, null 0.0003
  unit 0.0001: rls: mse/best 1.898, null 0.0003  ewridge: mse/best 1.000, null 0.0003

(b) holt, y = 10 + e (no trend), half_life = 50 clock units
  even                       rmse with trend (default): [1.006 1.002 1.013 0.996 0.996]   without: 1.002
  poisson                    rmse with trend (default): [10.155  3.467  3.142  9.702  7.426]   without: 1.005
  poisson rounded to 0.01    rmse with trend (default): [1.033 1.041 1.032 1.033 1.047]   without: 1.005

(c) quantile(0.99): share of targets above the line (nominal 0.0100)
  half_life None: error spec "m": this model needs a half_life, and none is given. Set half_life to a value in clock units, or to "inf" (in Python, float("inf")) for no decay.
  half_life 500.0: rows 80-399 0.0594   rows 5000+ 0.0131
  half_life 100.0: rows 80-399 0.0391   rows 5000+ 0.0245
  half_life 50.0: rows 80-399 0.0375   rows 5000+ 0.0384
```

Under the 2.2.0 build, the lines that differ:

```
rheon 2.2.0 schema 75
  unit 1: rls: mse/best 1.000, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.01: rls: mse/best 1.150, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.001: rls: mse/best 1.872, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.0001: rls: mse/best 1.898, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  half_life 500.0: rows 80-399 0.0664   rows 5000+ 0.0067
  half_life 100.0: rows 80-399 0.0359   rows 5000+ 0.0079
  half_life 50.0: rows 80-399 0.0242   rows 5000+ 0.0084
```

Under the build of 2026-12-13, the lines that differ:

```
rheon 2.1.0 schema 74
  unit 1: rls: mse/best 1.000, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.01: rls: mse/best 1.150, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.001: rls: mse/best 1.872, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  unit 0.0001: rls: mse/best 1.898, null 0.0001  ewridge: mse/best 1.000, null 0.0003
  half_life 500.0: rows 80-399 0.0664   rows 5000+ 0.0067
  half_life 100.0: rows 80-399 0.0359   rows 5000+ 0.0079
  half_life 50.0: rows 80-399 0.0242   rows 5000+ 0.0084
```

### `lead_withheld.py`

Covers [GAR-01](MODELS.md#gar-01), [GAR-02](MODELS.md#gar-02), [ARM-02](MODELS.md#arm-02), [SKT-01](MODELS.md#skt-01), [FLT-02](MODELS.md#flt-02) and [GLX-01](MODELS.md#glx-01).

```python
"""Lead's checks, part 2: how much of an ordinary stream the default start and serving gates
withhold. Each line: share of rows with a null output, and the reasons given."""
import sys, numpy as np, polars as pl, collections
from rheon import polars as rp
import rheon
print("rheon", rheon.__version__, "schema", rheon.schema_version() if callable(rheon.schema_version) else rheon.schema_version)

def run(spec, df):
    return rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")
def report(label, out, col):
    v = out[col].to_numpy().astype(float); null = np.isnan(v)
    first = int(np.argmax(~null)) if (~null).any() else None
    rs = collections.Counter(out["withheld_reason"].cast(pl.Utf8).to_numpy()[null].tolist()) if "withheld_reason" in out.columns else {}
    print(f"  {label:58s} null {null.mean():.3f}  first served row {first}  reasons {dict(rs)}")
    return v
def tryrun(label, make, df, col):
    try: return report(label, run(make(), df), col)
    except Exception as e: print(f"  {label:58s} error: {str(e)[:150]}")

# garch
print("\ngarch, default start")
for seed in range(3):
    rng = np.random.default_rng(400 + seed); n = 16384
    df = pl.DataFrame({"r": rng.standard_normal(n)})
    tryrun(f"i.i.d. normal returns, seed {seed}", lambda: rp.spec.garch("m", targets=["r"]), df, "var_r")
for seed in range(3):
    rng = np.random.default_rng(410 + seed); n = 16384; om, al, be = 0.05, 0.08, 0.90
    e = rng.standard_normal(n); h = np.empty(n); r = np.empty(n); h[0] = om / (1 - al - be); r[0] = np.sqrt(h[0]) * e[0]
    for i in range(1, n):
        h[i] = om + al * r[i - 1] ** 2 + be * h[i - 1]; r[i] = np.sqrt(h[i]) * e[i]
    df = pl.DataFrame({"r": r})
    v = tryrun(f"GARCH(1,1) 0.05/0.08/0.90, seed {seed}", lambda: rp.spec.garch("m", targets=["r"]), df, "var_r")
    if v is not None and (~np.isnan(v)).any():
        ok = ~np.isnan(v); ql = np.mean(h[ok] / v[ok] - np.log(h[ok] / v[ok]) - 1)
        print(f"      once served: QLIKE against the true variance {ql:.4f}")

# sarima
print("\nsarima, default start")
for seed in range(3):
    rng = np.random.default_rng(420 + seed); n = 6000
    df = pl.DataFrame({"y": rng.standard_normal(n)})
    tryrun(f"white noise fitted as (1,0,1), seed {seed}", lambda: rp.spec.sarima("m", targets=["y"], order=(1, 0, 1)), df, "pred_y")
    y = np.empty(n); y[0] = 0; e = rng.standard_normal(n)
    for i in range(1, n): y[i] = 0.7 * y[i - 1] + e[i]
    df = pl.DataFrame({"y": y})
    tryrun(f"AR(1) 0.7 fitted as (1,0,0), seed {seed}", lambda: rp.spec.sarima("m", targets=["y"], order=(1, 0, 0)), df, "pred_y")
    tryrun(f"AR(1) 0.7 fitted as (2,0,1), seed {seed}", lambda: rp.spec.sarima("m", targets=["y"], order=(2, 0, 1)), df, "pred_y")

# gmm on regimes that persist
print("\ngmm, 3 well-separated clusters in 2 dimensions")
for dwell in (1, 50, 400):
    rng = np.random.default_rng(430); n = 30000
    centres = np.array([[0, 0], [5, 0], [0, 5]], float); s = np.empty(n, int); s[0] = 0
    for i in range(1, n):
        s[i] = s[i - 1] if rng.random() > 1.0 / dwell else rng.integers(3)
    x = centres[s] + rng.standard_normal((n, 2))
    df = pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1]})
    for name in ("gmm", "kmeans"):
        try:
            kw = {"n_components": 3} if name == "gmm" else {"n_clusters": 3}
            out = run(getattr(rp.spec, name)("m", features=["x1", "x2"], half_life=float("inf"), **kw), df)
            col = [c for c in out.columns if c in ("cluster", "component", "label", "state")]
            lab = out[col[0]].to_numpy().astype(float); null = np.isnan(lab)
            rs = collections.Counter(out["withheld_reason"].cast(pl.Utf8).to_numpy()[null].tolist())
            print(f"  mean dwell {dwell:4d} rows  {name:7s} null {null.mean():.3f}  reasons {dict(rs)}")
        except Exception as ex:
            print(f"  mean dwell {dwell:4d} rows  {name:7s} error {str(ex)[:140]}")

# kalman with a fast coefficient half-life
print("\nkalman, 10 features, coefficients drifting; served share by coef_half_life")
rng = np.random.default_rng(440); n = 8000; k = 10
x = rng.standard_normal((n, k)); b = np.cumsum(rng.standard_normal((n, k)) * 0.05, axis=0)
y = np.einsum("ij,ij->i", x, b) + rng.standard_normal(n)
df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(k)}, "y": y})
for c in (5.0, 10.0, 20.0, 50.0):
    try:
        out = run(rp.spec.kalman("m", targets=["y"], features=[f"x{j}" for j in range(k)], coef_half_life=c, half_life=1000.0), df)
        p = out["pred_y"].to_numpy().astype(float); ok = ~np.isnan(p)
        rs = collections.Counter(out["withheld_reason"].cast(pl.Utf8).to_numpy()[~ok].tolist())
        rm = np.sqrt(np.mean((y[ok] - p[ok]) ** 2)) if ok.any() else float("nan")
        print(f"  coef_half_life {c:5.0f}: served {ok.mean():.3f}  rmse of served rows {rm:.2f}  reasons {dict(rs)}")
    except Exception as ex:
        print(f"  coef_half_life {c}: error {str(ex)[:140]}")

# glm poisson on a panel larger than the default refit budget allows
print("\nglm poisson, half_life 200, mean count about 55, a panel of 1,400 groups of 150 rows (defaults)")
rng = np.random.default_rng(450); G = 1400; m = 150
g = np.repeat(np.arange(G), m); xx = rng.standard_normal((G * m, 2))
yy = rng.poisson(np.exp(4.0 + 0.2 * xx[:, 0] - 0.1 * xx[:, 1])).astype(float)
df = pl.DataFrame({"g": g, "x0": xx[:, 0], "x1": xx[:, 1], "y": yy})
import warnings
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    try:
        out = run(rp.spec.glm("m", targets=["y"], features=["x0", "x1"], family="poisson", half_life=200.0, group="g"), df)
        p = out["pred_y"].to_numpy().astype(float).reshape(G, m); ok = ~np.isnan(p)
        print(f"  groups 0-1199: served {ok[:1200].mean():.3f}   groups 1300-1399: served {ok[1300:].mean():.3f}   warnings {len(wl)}: {[str(w.message)[:110] for w in wl[:2]]}")
    except Exception as ex:
        print("  error", str(ex)[:200])
```

Under the newest build:

```
rheon 2.2.0 schema 76

garch, default start
  i.i.d. normal returns, seed 0                              null 1.000  first served row None  reasons {'below_warm_rows': 64, 'not_identified': 16320}
  i.i.d. normal returns, seed 1                              null 1.000  first served row None  reasons {'below_warm_rows': 64, 'not_identified': 16320}
  i.i.d. normal returns, seed 2                              null 1.000  first served row None  reasons {'below_warm_rows': 64, 'not_identified': 16320}
  GARCH(1,1) 0.05/0.08/0.90, seed 0                          null 0.250  first served row 4096  reasons {'below_warm_rows': 64, 'not_identified': 4032}
      once served: QLIKE against the true variance 0.0006
  GARCH(1,1) 0.05/0.08/0.90, seed 1                          null 0.125  first served row 2048  reasons {'below_warm_rows': 64, 'not_identified': 1984}
      once served: QLIKE against the true variance 0.0002
  GARCH(1,1) 0.05/0.08/0.90, seed 2                          null 0.125  first served row 2048  reasons {'below_warm_rows': 64, 'not_identified': 1984}
      once served: QLIKE against the true variance 0.0008

sarima, default start
  white noise fitted as (1,0,1), seed 0                      null 1.000  first served row None  reasons {'below_warm_rows': 4, 'on_bound': 1966, 'not_identified': 4030}
  AR(1) 0.7 fitted as (1,0,0), seed 0                        null 0.015  first served row 93  reasons {'below_warm_rows': 3, 'not_identified': 90}
  AR(1) 0.7 fitted as (2,0,1), seed 0                        null 1.000  first served row None  reasons {'below_warm_rows': 5, 'not_identified': 5960, 'on_bound': 35}
  white noise fitted as (1,0,1), seed 1                      null 1.000  first served row None  reasons {'below_warm_rows': 4, 'on_bound': 1441, 'not_identified': 4555}
  AR(1) 0.7 fitted as (1,0,0), seed 1                        null 0.015  first served row 93  reasons {'below_warm_rows': 3, 'on_bound': 2, 'not_identified': 88}
  AR(1) 0.7 fitted as (2,0,1), seed 1                        null 1.000  first served row None  reasons {'below_warm_rows': 5, 'on_bound': 24, 'not_identified': 5971}
  white noise fitted as (1,0,1), seed 2                      null 1.000  first served row None  reasons {'below_warm_rows': 4, 'not_identified': 4152, 'on_bound': 1844}
  AR(1) 0.7 fitted as (1,0,0), seed 2                        null 0.010  first served row 62  reasons {'below_warm_rows': 3, 'on_bound': 6, 'not_identified': 53}
  AR(1) 0.7 fitted as (2,0,1), seed 2                        null 1.000  first served row None  reasons {'below_warm_rows': 5, 'on_bound': 7, 'not_identified': 5988}

gmm, 3 well-separated clusters in 2 dimensions
  mean dwell    1 rows  gmm     null 0.004  reasons {'below_warm_rows': 1, 'not_identified': 63, 'not_separated': 64}
  mean dwell    1 rows  kmeans  null 0.017  reasons {'below_min_weight': 3, 'below_warm_rows': 497}
  mean dwell   50 rows  gmm     null 1.000  reasons {'below_warm_rows': 1, 'not_identified': 63, 'not_separated': 448, 'not_converged': 29488}
  mean dwell   50 rows  kmeans  null 0.017  reasons {'below_min_weight': 3, 'below_warm_rows': 497}
  mean dwell  400 rows  gmm     null 1.000  reasons {'below_warm_rows': 1, 'not_identified': 63, 'not_separated': 4032, 'not_converged': 25904}
  mean dwell  400 rows  kmeans  null 0.017  reasons {'below_min_weight': 3, 'below_warm_rows': 497}

kalman, 10 features, coefficients drifting; served share by coef_half_life
  coef_half_life     5: served 0.000  rmse of served rows nan  reasons {'above_max_error_inflation': 8000}
  coef_half_life    10: served 0.997  rmse of served rows 1.34  reasons {'above_max_error_inflation': 27}
  coef_half_life    20: served 0.997  rmse of served rows 1.31  reasons {'above_max_error_inflation': 24}
  coef_half_life    50: served 0.997  rmse of served rows 1.45  reasons {'above_max_error_inflation': 24}

glm poisson, half_life 200, mean count about 55, a panel of 1,400 groups of 150 rows (defaults)
  groups 0-1199: served 0.973   groups 1300-1399: served 0.000   warnings 1: ['spec "m": at group "1280", its groups\' refits would hold more than refit_budget = 320 MiB at once, each group ']
```

Under the 2.2.0 build, the lines that differ:

```
rheon 2.2.0 schema 75
  coef_half_life     5: served 0.999  rmse of served rows 1.48  reasons {'below_min_weight': 12}
  coef_half_life    10: served 0.999  rmse of served rows 1.34  reasons {'below_min_weight': 12}
  coef_half_life    20: served 0.999  rmse of served rows 1.31  reasons {'below_min_weight': 12}
  coef_half_life    50: served 0.999  rmse of served rows 1.45  reasons {'below_min_weight': 12}
  groups 0-1199: served 0.973   groups 1300-1399: served 0.973   warnings 1: ['spec "m": at group "1280", its groups\' refits would hold more than refit_budget = 320 MiB at once, each group ']
```

### `lead_more.py`

Covers [GAR-04](MODELS.md#gar-04), [GRA-01](MODELS.md#gra-01) and [GRA-05](MODELS.md#gra-05).

```python
"""Lead's checks, part 3: dcc on a constant correlation, sgd's logistic loss on rare events,
fm away from unit scale."""
import numpy as np, polars as pl, collections
from rheon import polars as rp
import rheon
print("rheon", rheon.__version__)
def run(spec, df):
    return rp.ModelBank([spec]).fit_predict(df).select("m").unnest("m")

print("\ndcc, 3 GARCH(1,1) series with a constant correlation of 0.5, 16,384 rows")
for seed in range(2):
    rng = np.random.default_rng(500 + seed); n = 16384; k = 3
    C = np.full((k, k), 0.5) + 0.5 * np.eye(k); L = np.linalg.cholesky(C)
    e = rng.standard_normal((n, k)) @ L.T; r = np.empty((n, k)); h = np.full(k, 1.0)
    for i in range(n):
        r[i] = np.sqrt(h) * e[i]; h = 0.05 + 0.08 * r[i] ** 2 + 0.90 * h
    df = pl.DataFrame({f"y{j}": r[:, j] for j in range(k)})
    try:
        out = run(rp.spec.dcc("m", targets=[f"y{j}" for j in range(k)], half_life="inf"), df)
        cc = [c for c in out.columns if c.startswith("corr")]
        v = out[cc[0]].to_numpy().astype(float); null = np.isnan(v)
        rs = collections.Counter(out["withheld_reason"].cast(pl.Utf8).to_numpy()[null].tolist())
        print(f"  seed {seed}: column {cc[0]} null {null.mean():.3f} reasons {dict(rs)}; running sample correlation of the same rows: {np.corrcoef(r[:, 0], r[:, 1])[0, 1]:.3f} (truth 0.5)")
    except Exception as ex:
        print("  error", str(ex)[:200])

print("\nsgd(loss='logistic') against glm(binomial), 1% events, half_life 500, 40,000 rows")
for seed in range(3):
    rng = np.random.default_rng(510 + seed); n = 40000
    x = rng.standard_normal((n, 2)); eta = -4.8 + 0.6 * x[:, 0] - 0.4 * x[:, 1]; p = 1 / (1 + np.exp(-eta))
    y = (rng.random(n) < p).astype(float)
    df = pl.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})
    res = []
    for name, spec in (("sgd", rp.spec.sgd("m", targets=["y"], features=["x1", "x2"], loss="logistic", half_life=500.0)),
                       ("glm", rp.spec.glm("m", targets=["y"], features=["x1", "x2"], family="binomial", half_life=500.0))):
        try:
            out = run(spec, df); q = out["pred_y"].to_numpy().astype(float); ok = ~np.isnan(q); ok[:10000] = False
            res.append(f"{name}: mean predicted rate {q[ok].mean():.4f}, served {(~np.isnan(q)).mean():.3f}")
        except Exception as ex:
            res.append(f"{name}: error {str(ex)[:120]}")
    print(f"  seed {seed}: true mean rate {p[10000:].mean():.4f}, realised {y[10000:].mean():.4f} | " + " | ".join(res))

print("\nfm at the defaults, y = 0.5 z1 - 0.3 z2 + 0.4 z1 z2 + e, features fed as z * unit, 20,000 rows")
for unit in (1.0, 3.0, 10.0, 0.01):
    rng = np.random.default_rng(520); n = 20000
    z = rng.standard_normal((n, 2)); y = 0.5 * z[:, 0] - 0.3 * z[:, 1] + 0.4 * z[:, 0] * z[:, 1] + rng.standard_normal(n)
    df = pl.DataFrame({"x1": z[:, 0] * unit, "x2": z[:, 1] * unit, "y": y})
    try:
        out = run(rp.spec.fm("m", targets=["y"], features=["x1", "x2"], half_life=float("inf")), df)
        q = out["pred_y"].to_numpy().astype(float)
        print(f"  unit {unit:g}: rmse rows 10,000 on {np.sqrt(np.nanmean((y[10000:] - q[10000:]) ** 2)):.4g} (noise 1.0; no model {y[10000:].std():.3f}); null {np.isnan(q).mean():.3f}; non-finite {np.isinf(q).sum()}")
    except Exception as ex:
        print(f"  unit {unit}: error {str(ex)[:160]}")
```

Under the newest build:

```
rheon 2.2.0

dcc, 3 GARCH(1,1) series with a constant correlation of 0.5, 16,384 rows
  seed 0: column corr_y0_y1 null 1.000 reasons {'below_warm_rows': 128, 'not_identified': 16256}; running sample correlation of the same rows: 0.478 (truth 0.5)
  seed 1: column corr_y0_y1 null 1.000 reasons {'below_warm_rows': 128, 'not_identified': 16256}; running sample correlation of the same rows: 0.466 (truth 0.5)

sgd(loss='logistic') against glm(binomial), 1% events, half_life 500, 40,000 rows
  seed 0: true mean rate 0.0104, realised 0.0099 | sgd: mean predicted rate 0.0329, served 1.000 | glm: mean predicted rate 0.0103, served 0.975
  seed 1: true mean rate 0.0104, realised 0.0112 | sgd: mean predicted rate 0.0334, served 1.000 | glm: mean predicted rate 0.0118, served 0.969
  seed 2: true mean rate 0.0106, realised 0.0108 | sgd: mean predicted rate 0.0339, served 1.000 | glm: mean predicted rate 0.0119, served 0.981

fm at the defaults, y = 0.5 z1 - 0.3 z2 + 0.4 z1 z2 + e, features fed as z * unit, 20,000 rows
  unit 1: rmse rows 10,000 on 1.006 (noise 1.0; no model 1.216); null 0.000; non-finite 0
  unit 3: rmse rows 10,000 on 1.09 (noise 1.0; no model 1.216); null 0.000; non-finite 0
  unit 10: rmse rows 10,000 on 2.552e+05 (noise 1.0; no model 1.216); null 0.000; non-finite 0
  unit 0.01: rmse rows 10,000 on 1.215 (noise 1.0; no model 1.216); null 0.000; non-finite 0
```

Under the 2.2.0 build, the lines that differ:

```
  unit 1.0: error module 'rheon.spec' has no attribute 'fm'
  unit 3.0: error module 'rheon.spec' has no attribute 'fm'
  unit 10.0: error module 'rheon.spec' has no attribute 'fm'
  unit 0.01: error module 'rheon.spec' has no attribute 'fm'
```
