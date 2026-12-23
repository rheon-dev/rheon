<!-- kind: record -->
# Review of 2026-12-23: the model families

The fourteen model families, as their reviewers wrote them, with the lead's note under each finding. The summary, the tables and how to read these records are in [README.md](README.md); the areas that cut across the models are in [CROSS-CUTTING.md](CROSS-CUTTING.md); the second run and the lead's checks are in [VERIFICATION.md](VERIFICATION.md).

| Area | Findings filed | Counted here |
|---|---|---|
| [Solve family: ewridge, rls, lasso and their solvers](#area-slv) | 8 | 7 |
| [Robust regression: `huber`, `quantile`, `expectile`](#area-rob) | 5 | 5 |
| [Filters: `kalman` and `holt`](#area-flt) | 5 | 5 |
| [Generalized linear models and Tobit](#area-glx) | 7 | 6 |
| [Classification](#area-cls) | 4 | 4 |
| [Gradient, kernel and neighbour models](#area-gra) | 8 | 8 |
| [Forests, trees, rules and tree ensembles](#area-frs) | 8 | 8 |
| [The GARCH family, `dcc`, `deco`, `dist_fit` and `tails`](#area-gar) | 8 | 8 |
| [High-frequency models: realized, power_variation, rcov, hawkes, bars](#area-hfq) | 6 | 6 |
| [Moments, covariance, PCA and dependence](#area-mom) | 8 | 8 |
| [Time-series models](#area-arm) | 7 | 7 |
| [Change points, regimes and drift detectors](#area-chg) | 7 | 7 |
| [Inference: standard errors, intervals and tests](#area-inf) | 5 | 5 |
| [Sketches, window operators, isotonic and clustering](#area-skt) | 8 | 8 |

<a id="area-slv"></a>
## Solve family: ewridge, rls, lasso and their solvers (SLV)

### Coverage (SLV)

Read: the builders' docstrings of `ewridge`, `rls` and `lasso` in full; the three models' sections
of `docs/models/regression.md`; `ewridge/inflation.rs` in full; `lasso.rs` lines 1300 to 1480 (the
solve, its warm start and its counters) and `gramfit/cd.rs` lines 195 to 235 (the warm-up
exemption); the head of `rls.rs` (lines 1 to 130, the prior and its unit); the changelog and plan
entries for the default ridge, the bound gate, plan entries 753, 763, 777, 788, 792 and 802; the
commit lists of `ewridge.rs`, `rls.rs`, `lasso.rs`, `solve.rs` and `qp.rs`. The rest of
`ewridge.rs`, `ewridge/readiness.rs`, `ewridge/sum_unit.rs`, `solve.rs`, `qp.rs`, `lincon.rs`,
`constraint.rs`, `warmup.rs` and the two `gramfit` files was **not read line by line**; those were
tested from outside against closed forms, scikit-learn and scipy.

Ran: twenty-one scripts of this review (`ref.py`, `s1_defaults.py` to `s20_evidence.py`) and
eight scripts of the earlier rounds (folder `earlier/`), all under the newest build; the ones that
bear on "since when" also under the builds of 2026-12-13 and 2026-12-11. Outputs are beside the
scripts, named by build (`.b5.out` the newest, `.b4.out` 2026-12-13, `.b1.out` 2026-12-11). The
2.2.0 build was not available while this was written and nothing here was run under it.

Not covered: `session_shrink`, `window_size` and its snapshots,
`target_gaps="pairwise"`, `feature_sets`, `gram_block_rows` and `gram_threads`, `prior_from` and
`prior_weight`, `coef_prior` as a column, `positive=True`, `rheon.gram`, saved states,
`embargo` and `label_clock`. Nothing in the Rust tests was run.

### How this area got here (SLV)

All three models date from the first day of the repository (2026-08-30); `ewridge.rs` has 174
commits, `lasso.rs` 122, `rls.rs` 71. The history since the review of 2026-12-11 is a history of
`ewridge` being repaired at its defaults and of those repairs being carried, one at a time and
each as its own plan entry, to the models beside it:

- 2026-12-12 (`a39b55d04`): `ewridge`'s warm-up gate became the bound
  `sqrt(1 + edf / (n_kish - edf - 1)) <= sqrt(2)`, its `sigma` was deflated, and a grid's
  selection got one scoring memory.
- 2026-12-13 (`e14020806`): `ewridge`, `huber` and `quantile` got a default ridge that is relative
  to each feature's variance (`ridge_factor * c_ii`), so the default fit no longer depends on the
  features' units. `rls` was not in that change: its prior `delta` kept its default of 1.0.
- 2026-12-15 and 2026-12-16 (plan entries 753 and 777): the default `min_weight` floor reads
  Kish's size, in `lasso` too.
- 2026-12-18 (plan entry 763): `rls` took `ewridge`'s bound gate; 2026-12-21 (plan entry 792)
  credited `rls`'s fading prior in it.
- 2026-12-19 (plan entry 788): `rls`'s `delta` and the sum-scale ridge became counts of rows of
  the stream's mean weight, so a constant factor on the weights moves no fit.

The sum of this, measured: **`ewridge` at its defaults is now right.** It equals the closed-form
exponentially weighted ridge to 1e-11 of a standard error on every stream tried (thirty
combinations of units, correlation, tails, weights and width, and a clock with overnight and
weekend gaps), withholds 0.4% to 4.4% of a 3,000-row stream, and its first served predictions
carry 1.3 to 1.45 noise standard deviations where the earlier review measured 3 to 25. The
constrained solvers agree with scipy.

The models beside it have each received some of the repairs and not others, and that is where
the wrong numbers now are. `rls` has `ewridge`'s gate and a prior that is free of the weights'
unit, but its prior is still an absolute number in the features' and the target's raw units and
still penalises the intercept, which is exactly the defect the relative ridge removed from
`ewridge` ([SLV-01](#slv-01)); its `sigma`, `zscore` and `se_coef` did not get the deflation `ewridge`'s did
([SLV-04](#slv-04)). `lasso` has the Kish floor but not the gate ([SLV-05](#slv-05)), its penalties are still absolute
in the target's unit ([SLV-03](#slv-03)), and its coordinate descent still starts every path point but the
first from its neighbour, as it did on 2026-08-30, under a cap of 100 sweeps that the surrounding
work has treated as a matter of counting (the counter, the warm-up exemption for the counter, a
faster sweep from 40 features) and not as a question of whether the served fit is the lasso
([SLV-02](#slv-02)). The pattern is one of uniform rules applied model by model: a model is correct on the
axes someone has walked it along, and `rls` and `lasso` have been walked along fewer.

### Findings (SLV)

<a id="slv-01"></a>
#### SLV-01: `rls`'s default prior `delta = 1` is absolute in the raw units of the features and the target, so features in small units lose their slopes and a target or feature with a level is predicted many noise sds off, served and unwarned

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults, on ordinary data (features in return units, a price-like
  target, a feature that is a level), served predictions are 4 to 48 noise standard deviations
  off for hundreds to thousands of rows, or for the whole stream without decay, with no notice.
- **Where:** `crates/rheon-core/src/rls.rs:8-9` and `:41-47` (`A_0 = delta m I`, "the intercept is
  penalized too", "Its unit is the features' squared, summed"); `python/rheon/_spec.py:2351-2357`
  (`delta`, default `1.0`).
- **What happens:** the prior adds `delta` to every diagonal entry of `A = sum w z z'`, intercept
  included, and pulls every coefficient to 0. That is one pseudo-row only for a column of unit
  scale. (a) A feature of spread `s` gets its slope shrunk by `n s^2 / (n s^2 + delta)`: at
  `s = 1e-4` the prior is worth `1e8` rows. (b) The intercept is shrunk by `n / (n + delta)`, so a
  target with mean `c` is predicted `c / (n + 1)` low: nothing against a centred target, 100 /
  (n + 1) against a price near 100 with noise 0.05. (c) A feature with a large mean against its
  spread is nearly collinear with the intercept; the fit needs a large intercept to use it, the
  prior charges for that intercept, and the slope is given up instead. Under a finite half-life
  the prior fades as `0.5^(t / half_life)` and the fit recovers after roughly
  `half_life * log2(prior / data)` rows (about 15,000 rows at `half_life = 500` and `s = 1e-4`);
  under `half_life = inf` it never fades. The noise gate does not see any of it: it measures
  variance, and since plan entry 792 it credits the prior as information, so a dominant prior opens
  it sooner (six rows withheld at feature scale 1e-4 against eight at scale 1, `s3_rls_units.py`)
  on predictions whose error is all bias.
- **Evidence:** `s13_rls_level.py`, newest build; 20,000 rows, two unit-scale drivers, noise sd
  0.05; root mean square of `pred - y` in noise sds (1.0 is the noise itself). `ewridge` at its
  defaults is the reference; it equals the closed form (see "Checked and found sound").

  | stream, defaults, `half_life = inf` | rows 20-100 | 100-1,000 | 1,000-5,000 | 5,000-20,000 | `ewridge` |
  |---|---|---|---|---|---|
  | target centred, unit features | 1.09 | 1.04 | 1.00 | 0.99 | same |
  | the same target plus 100 | 47.6 | 6.5 | 1.34 | 1.01 | 1.09, 1.04, 1.00, 0.99 |
  | one feature fed as a level, `4.0 + 0.05 z` | 10.6 | 9.3 | 7.1 | 4.0 | 1.09, 1.04, 1.00, 0.99 |
  | features in return units, `1e-4 z` | 11.2 | 11.1 | 11.1 | 11.2 | 1.09, 1.04, 1.00, 0.99 |

  At `half_life = 500` the same four rows read 1.09 / 46.4 / 10.6 / 11.2 in rows 20-100 and the
  last two are still 3.3 and 11.0 in rows 1,000-5,000. `rls` served 99.97% of rows in every case
  and raised no warning. With `delta = 1e-9` (level target) or `delta = 1e-12` (return-unit
  features) `rls` equals `ewridge` in every band. `s3_rls_units.py`: with features at scale
  `1e-4` and `half_life = inf`, the fitted slopes times the scale are `[0.0002, -0.0001, 0.0000]`
  after 20,000 rows against a truth of `[1, -0.5, 0.25]`, and the out-of-sample mean squared error
  is 2.29 where the noise is 1.00 and `var(y)` is 2.31: the model predicts the mean. At scale
  `1e-2`, 20,000 rows, the slopes are two thirds of the truth and the error 1.21. `s11_bounds.py`:
  a target at level `1e6` with unit noise gives a mean squared error of 125,000 over rows 2,000 to
  4,000 and slopes of the wrong sign. On the yardstick these are categorical.
  `s18_sum_parity.py`: `ewridge(ridge=1, ridge_scale="sum")` equals `rls` to 1e-12 on these streams
  and so shows the same 47.5 on the level target; there it is a setting the user chose, in `rls`
  it is the default.
- **How it got here:** `delta = 1.0` is the textbook start `P_0 = I / delta` and was the default at
  1.0.0 (2026-10-13), whose docstring already gave its unit as "the features' squared, summed over
  rows" and said that it "penalizes the intercept too": the unit was documented, and the default
  was never sized against it. The earlier review's EWR-02 found the same absolute number in
  `ewridge`'s default ridge; the repair of 2026-12-13 made `ewridge`'s, `huber`'s and `quantile`'s
  default relative to each feature's variance and left the intercept unpenalised. `rls` refuses
  `standardize` ("since its prior (`delta`, `coef_prior`) is in the features' own units") and was
  left out. Plan entry 788
  (2026-12-19) then made `delta` free of the *weights'* unit, and plan entries 763 and 792 gave
  `rls` the noise gate and credited the prior inside it, so the prior has been reworked three
  times since without its unit in the features and the target being put to the same test. The
  guide recommends `rls` for "exact every-row solve or ill-conditioned features", the case in which
  a level feature is most likely.
- **Since:** the build of 2026-12-11 (`s13_rls_level.b1.out` gives the same 47.56 and 6.53), and by
  the docstring every release since 1.0.0.
- **A better answer:** make the default prior scale-free, as `ewridge`'s now is. The least change:
  leave the intercept out of the prior (centre on the running means as `ewridge` does, or give the
  intercept's row a prior that is negligible in any unit), and size each slope's prior from
  the feature's own running second moment about its mean, `delta * c_ii`, re-sized lazily with the
  machinery plan entry 788 already built for the mean weight. Failing that, default `delta` to a
  value that is negligible in any unit and let the noise gate, which `rls` now has, do the early
  rows' work; and raise the ridge-dominance notice that `ewridge` raises when
  `delta T m` is not small against the smallest diagonal entry of the data's part of `A`.
- **Checked:** run (newest build; builds of 2026-12-13 and 2026-12-11), derived.
- **The lead's note:** Also filed as [DFL-01](CROSS-CUTTING.md#dfl-01), [ARC-01](CROSS-CUTTING.md#arc-01) and [OUT-01](CROSS-CUTTING.md#out-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-slv-01). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), part (a) of `lead_units_clock.py`: with features at a unit of 0.001 `rls` reads 1.872 times the best achievable error, which is the error of no fit, and `ewridge` reads 1.000; the same to the digit under the newest build, the 2.2.0 build and the build of 2026-12-13. In the released 2.2.0.

<a id="slv-02"></a>
#### SLV-02: `lasso`'s descent restarts every path point but the first from its neighbour at each solve, so on correlated features the default 100 sweeps never reach the lasso solution and the served coefficients and predictions are several standard errors off

- **Kind:** implementation, accumulated decision
- **Severity:** High. At the defaults, on 20 to 50 features with pairwise correlation 0.7 to 0.9,
  served coefficients are 2 to 10 standard errors from the estimator the documentation states,
  the support differs, and out-of-sample error is 44% above the converged fit's in one case and
  twice it in another, on every solve of the stream; the only trace is a counter.
- **Where:** `crates/rheon-core/src/lasso.rs:1372-1390` (the start is `prev[j][0]`, the previous
  solve's largest-penalty solution) and `:1391-1407` (each later penalty continues from the one
  before it in this solve); `python/rheon/_spec.py:2560-2565` (`max_iter`, default 100, "warm-started
  from the previous solve and path neighbor").
- **What happens:** at each solve the first path point starts from its own last solution, which
  the rows since have barely moved, and converges in a few sweeps. Every other path point starts
  from the solution of the next stronger penalty, which is far from its own, and gets 100 cyclic
  sweeps. Cyclic coordinate descent contracts at a rate set by the conditioning (the docstring's
  own "roughly kappa / 4 sweeps per e-fold"); with an equicorrelated block of 20 features at 0.9
  the condition number is 181, so 100 sweeps buy about two e-folds from a distant start. Because
  the path point's own previous solution is discarded, the work never accumulates: the fit is as
  unconverged on row 6,000 as on row 600. The model already keeps every path point's last
  solution (`self.beta`), so the better start costs no state. The docstring's advice is to raise
  `max_iter` "if `solve_failures` rises" on "nearly collinear features"; but a pairwise correlation
  of 0.7 is not near collinearity, the counter rises on every solve whether or not the fit is
  off (below), and paying for the distance again at every solve costs 16 to 70 times the default in the cases where
  the fit is off (`s12_lasso_unconv.py`: 17 against 319, 153 against 2,470, 92 against 2,298 and
  57 against 3,992 microseconds a row).
- **Evidence:** `s6_lasso_conv.py`, newest build, `half_life = inf`, 3,000 rows, 20 features with
  pairwise correlation 0.9, penalties `[0.3, 0.1, 0.03, 0.01]`, everything else default; the
  reference is scikit-learn's `Lasso` on the same standardized rows, and the Karush-Kuhn-Tucker
  conditions computed in numpy:

  | penalty | objective, library | objective, scikit-learn | KKT violation, library | largest slope difference | nonzero, library / reference |
  |---|---|---|---|---|---|
  | 0.1 | 0.867119957586 | 0.867119957586 | 5e-10 | 2e-9 | 3 / 3 |
  | 0.03 | 0.740881 | 0.732146 | 0.029 (the penalty is 0.03) | 0.154 = 2.7 se | 16 / 14 |
  | 0.01 | 0.607033 | 0.599375 | 0.019 | 0.125 = 2.2 se | 20 / 19 |

  With `max_iter = 100000` the library equals scikit-learn to 3e-9 at every penalty, so the
  estimator is right and the stopping is not. No warning is raised. `s12_lasso_unconv.py` (6,000
  rows, five penalties down to 0.003, default against `max_iter = 100000`, second half of the
  stream; newest build, and the build of 2026-12-13 gives the same table to the digit):

  | features, correlation, half-life | `solve_failures` | worst coefficient gap | out-of-sample mse at 0.03: default / converged | at 0.01 | at the selected 0.003 |
  |---|---|---|---|---|---|
  | 20, 0.5, 500 | 2,928 | 0.00 se | 1.0626 / 1.0626 | 1.0335 / 1.0335 | 1.0305 / 1.0305 |
  | 20, 0.7, 500 | 2,928 | 0.22 se | 1.0866 / 1.0839 | 1.0365 / 1.0355 | 1.0305 / 1.0304 |
  | 20, 0.9, 500 | 2,569 | 2.2 se | 1.1678 / 1.1698 | 1.0314 / 1.0462 | 1.0314 / 1.0310 |
  | 20, 0.9, inf | 19,853 | 3.9 se | 1.1752 / 1.1625 | 1.0211 / 1.0384 | 1.0233 / 1.0217 |
  | 50, 0.7, 500 | 2,732 | 6.0 se | 1.6685 / 1.1554 | 1.2089 / 1.0215 | 1.0774 / 1.0068 |
  | 50, 0.9, 2000 | 1,262 | 10.6 se | 1.2865 / 1.3732 | 1.0309 / 1.0396 | 1.0167 / 0.9941 |

  On 50 features at correlation 0.7 the default serves 1.0774 at the selected penalty where the
  converged fit serves 1.0068: the 0.071 it adds is twice the whole estimation error such a fit
  should carry (51 unknowns over a Kish size of 1,443, 0.035 of the noise variance). At penalty
  0.03 the default serves 1.67 where the lasso gives 1.16. Where the unconverged fit happens to score
  better (20 features at 0.9, penalty 0.01) it does so as an early-stopped fit from a stronger
  penalty, which is a different estimator from the one the path point is named for; the ranking of
  the path and `penalty_selected` are then a ranking of stopping points (the selected penalty
  differed on 53% of second-half rows in the third case). `solve_failures` rises in the case where
  nothing is wrong too (correlation 0.5: 2,928 failures, coefficients and errors equal to the four
  digits printed), so the counter does not separate a descent that stopped 2e-5 short from one
  that stopped 10 standard errors short.
  The mechanism, shown with the library alone (`s17_lasso_single.py`, newest build): the penalty
  0.03 fitted as a path of one, where it is the first point and so starts from its own last
  solution, against the same penalty as the second point of `[0.3, 0.03]`, and against
  `max_iter = 100000`:

  | 0.03 fitted | 20 features, 0.9, no decay: largest slope gap / out-of-sample mse | 50 features, 0.7, half-life 500 | cpu, microseconds a row |
  |---|---|---|---|
  | alone (own warm start) | 2.9e-4 / 1.1390 | 2.9e-3 / 1.1552 | 53 / 22 |
  | second of a path (neighbour's start) | 0.156 / 1.1548 | 0.477 / 2.3465 | 51 / 29 |
  | converged | 0 / 1.1389 | 0 / 1.1554 | 703 / 707 |

  The same penalty on the same rows serves an out-of-sample error of 2.35 as a path point and 1.155
  alone. Both count a failure on every solve (2,954 and 683 in each pair), so the counter is the
  same for a fit that is right to three digits and one that doubles the error.
- **How it got here:** the start from "the previous solve's largest-penalty solution" is in the
  first commit of the model (2026-08-30, the lasso path task). The 1.0.0 docstring argued for 100
  sweeps from a measurement on features correlated at `0.8^|i-j|`, a banded design whose
  conditioning is mild, and said "a solve here starts from the last solve's fit", which is true of
  the first path point only. A review of 2026-09-12 found that nothing counted the cap and added
  `solve_failures`; later work exempted warm-up from the count (`gramfit::young`), and plan work
  of 2026-11-20 made a sweep faster from 40 features up. Each step treated the cap as something
  to report or to make cheaper; none asked whether the fit served at the cap is the lasso on a
  factor-like design, which is the usual shape of correlated signals. The project's own parity
  checks (statsmodels, `enet_path`) run on designs that converge.
- **Since:** the build of 2026-12-11 gives the table above to the digit (`s6_lasso_conv.b1.out`); by the code's history, every release.
- **A better answer:** start each path point from its own solution at the previous solve (already
  held), falling back to the neighbour only on the first solve or after a restart; the Gram moves
  by `O(1/n_eff)` between solves, so a handful of sweeps then reaches `tol` and the per-row cost
  falls as well (the converged runs above cost 2 to 70 times the default only because they redo
  the whole distance every solve). Run the sweeps on the active set and check the full set once,
  as the references do. Report non-convergence by its size, the largest KKT violation over the
  penalty, and warn when it is not small, so that a miss of 1e-9 and a miss of the size of the
  penalty are not the same count.
- **Checked:** run (newest build, builds of 2026-12-13 and 2026-12-11), read.
- **The lead's note:** The second run: [confirmed, smaller](VERIFICATION.md#v-slv-02). It needs slopes of opposite sign across a correlated block (a long-short spread on correlated signals). With a quarter of 20 or 50 slopes nonzero, or all of one sign, the default fit agrees with the reference to 0.1 of a standard error. What holds everywhere is that `solve_failures` rises on every solve whether the miss is 1e-10 or the size of the penalty, so it cannot tell the user which case they are in. Kept High, at the low end. In the released 2.2.0.

<a id="slv-03"></a>
#### SLV-03: `lasso` penalties are absolute in the target's unit, so the documentation's grid on a target in return units zeroes every slope at every penalty, selects the first penalty and reports nothing

- **Kind:** theory, accumulated decision
- **Severity:** Medium. `penalties` has no default, so the user chooses it, but the guide's grid
  (`[0.3, 0.1, 0.03, 0.01]`) is silently an all-zero model on any target whose spread is below
  about 0.01, which is every return series; the result looks like "no signal".
- **Where:** `crates/rheon-core/src/lasso.rs:1391-1396` (the penalty is compared with
  `c_i = cov(x_i, y) / s_i`, which carries the target's unit); `docs/models/regression.md`, the
  `lasso` update and example.
- **What happens:** features are standardized, the target is not. The largest useful penalty is
  `max_i |c_i| <= s_y`, so a grid has meaning only relative to the target's spread, and the same
  grid selects a different sparsity when volatility moves. The how-to on choosing columns on the path
  tells the user to scale `penalties` to the target's spread; nothing checks that it was done.
- **Evidence:** `s15_lasso_target_units.py`, newest build, 5,000 rows, five features, half-life
  500, the same stream fed in basis points and in decimal returns (times `1e-4`):

  | target | nonzero slopes at 0.3 / 0.1 / 0.03 / 0.01 | selected | out-of-sample R2 by penalty | warnings |
  |---|---|---|---|---|
  | basis points | 4 / 4 / 4 / 5 | 0.01 | 0.615 / 0.706 / 0.716 / 0.717 | 0 |
  | decimal returns | 0 / 0 / 0 / 0 | 0.3 | -0.001 at each | 0 |

- **How it got here:** the earlier review filed this as LIN-05 (Low, read); it stands. Since then
  the default ridge of `ewridge`, `huber` and `quantile` was made relative to the data and the
  weights' unit was removed from seven models, so `lasso`'s penalty is now the one regularizer in
  this family whose meaning still depends on a unit of the data.
- **Since:** not run on older builds; by the code, every release.
- **A better answer:** state penalties as fractions of the target's running spread (multiply by
  `s_y`, which the solve already has for its stopping rule), or accept that as an option and make
  it the documented form; either way raise a notice when every path point of a target is all
  zeros once the floor is met, naming `max_i |c_i|` as the largest penalty that keeps a slope.
- **Checked:** run (newest build).

<a id="slv-04"></a>
#### SLV-04: `rls` did not get the deflated `sigma` that `ewridge` got, so its `sigma`, `zscore` and `se_coef` run wide for the first few half-lives

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A diagnostic that misstates its own uncertainty: z-scores about 10% small
  and coefficient standard errors 14% to 50% wide over the first 100 rows at a half-life of 100,
  and twice too wide early under unequal weights.
- **Where:** `crates/rheon-core/src/rls.rs:188` (the `se_coef` read) and the shared `emit_se_coef`
  docstring ("`sigma * sqrt(s2 / s1 * diag(A^-1))` in `rls`"); the deflator `rls` lacks is
  `crates/rheon-core/src/ewridge/warmup.rs:13`.
- **What happens:** `sigma` is the running mean of squared out-of-sample errors. The early errors
  carry the estimation error of a young fit (1.25 to 1.4 noise sds), and they stay in the mean for
  as long as the memory holds them. `ewridge` divides each squared error by its own inflation
  before folding it (2026-12-12) and reads `se_coef` on the deflated scale; `rls` does neither.
- **Evidence:** `s7_sigma_se.py`, newest build, 400 independent groups, five features, unit
  Gaussian noise, half-life 100. "Monte Carlo sd" is the standard deviation of the coefficient
  across the 400 groups at that row (its own standard error is about 3.5% a coefficient, 1.6%
  over five slopes).

  | row | rms of `pred - y` | `rls` rms `sigma` | `rls` var(`zscore`) | `rls` `se_coef` / Monte Carlo sd (slopes) | `ewridge` `se_coef` / Monte Carlo sd |
  |---|---|---|---|---|---|
  | 20 | 1.25 | 1.42 | 0.84 | 1.50 | 1.01 |
  | 40 | 1.10 | 1.27 | 0.77 | 1.28 | 1.00 |
  | 100 | 1.00 | 1.12 | 0.80 | 1.14 | 1.01 |
  | 300 | 1.02 | 1.03 | 0.98 | 1.06 | 1.02 |
  | 599 | 1.01 | 1.02 | 1.00 | 1.05 | 1.03 |

  Under lognormal weights (sigma 1) the `rls` ratio is 2.10, 1.69, 1.37, 1.18 and 1.13 at the same
  rows, where `ewridge` reads 0.82 (on the 11% of groups served), 0.96, 1.06, 1.09 and 1.08.
- **How it got here:** the earlier review's STR-04 (the plain mean of warm-up errors) and RDG-03
  (`se_coef` on the predictive scale) were both answered in `ewridge`; plan entry 763 then gave
  `rls` `ewridge`'s gate, on the argument that the two models are the same fit, without the
  deflation that the gate was introduced beside.
- **Since:** the build of 2026-12-13 gives the same `rls` numbers at every row of the table; not
  run on older builds.
- **A better answer:** fold each squared error divided by `1 + h_t`, the row's own leverage, which
  `rls` has exactly from its factor at no extra cost (it is the classic recursive-residual
  identity), and read `se_coef` from that scale.
- **Checked:** run (newest build and the build of 2026-12-13).

<a id="slv-05"></a>
#### SLV-05: `lasso` still opens on a count of rows, so its weak-penalty path points serve their first predictions at 2.2 to 2.4 noise sds

- **Kind:** accumulated decision
- **Severity:** Low. The first ten or so rows of each group, at the weakest penalties only; the
  selected prediction is not affected (1.49).
- **Where:** `python/rheon/_spec.py`, `lasso` ("Default `min_weight` equals unknowns",
  `max_error_inflation` opt-in); `docs/models/regression.md`, the `lasso` table.
- **What happens:** `lasso` serves from Kish's size `k + 1`. A path point with a weak penalty is
  then close to an exactly determined least-squares fit, the case the bound gate was introduced
  for in `ewridge` (2026-12-12) and extended to `rls` (2026-12-18).
- **Evidence:** `s4_lasso_first.py`, newest build, 300 groups, 20 features of which 3 matter, unit
  noise; rms of `pred - y` at the first served row (row 21 or 22) and 4, 10 and 30 rows on:

  | penalty | first served | +4 | +10 | +30 |
  |---|---|---|---|---|
  | 0.3 | 1.41 | 1.28 | 1.25 | 1.17 |
  | 0.03 | 1.68 | 1.48 | 1.36 | 1.15 |
  | 0.01 | 2.21 (2.37 without decay) | 1.82 | 1.56 | 1.20 |
  | selected | 1.49 | 1.27 | 1.24 | 1.14 |

- **How it got here:** the bound gate replaced the row floor in `ewridge` on 2026-12-12 and in
  `rls` on 2026-12-18 (plan entry 763); plan entry 777 (2026-12-16) moved `lasso`'s floor to Kish's
  size and left it a floor.
- **Since:** the build of 2026-12-13 gives the same table.
- **A better answer:** gate each path point on the bound with its own effective degrees of
  freedom (the number of nonzero slopes plus the intercept is the usual estimate), which opens the
  strong penalties earlier than today and the weak ones later.
- **Checked:** run (newest build and the build of 2026-12-13, equal).
- **The lead's note:** Counted under [DEC-02](CROSS-CUTTING.md#dec-02): the same defect, met here from another side.

<a id="slv-06"></a>
#### SLV-06: under `half_life = inf` `ewridge` and `lasso` solve on every row by default, three to nine times the cost of the weight schedule that every finite half-life gets, for the same out-of-sample error; and the finite schedule itself moves 28% of predictions by more than 0.1 of a standard error

- **Kind:** performance, accumulated decision
- **Severity:** Medium for the cost (several times what the method needs, at a setting the guides
  use throughout); Low for the schedule's effect on the numbers.
- **Where:** `python/rheon/_spec.py:1866-1873` (`solve_every`: "under `half_life = inf` or `lam`,
  defaults to solving every row"; otherwise a solve when the weight learned since the last one
  reaches `ln(2) / 50` of the current weight).
- **What happens:** the weight rule is as natural without decay as with it (it spaces solves
  geometrically, 1.4% of the rows so far), but the default switches it off exactly when the
  half-life is infinite, and an `O(k^3)` solve then runs on every row. Separately, the two
  defaults embody two different standards: exactness on every row without decay, and "slightly
  older coefficients" with it.
- **Evidence:** `s10_perf.py`, process CPU time on one thread, minimum of five (three at 100
  features), microseconds a row, newest build (the build of 2026-12-13 gives ratios of 1.7, 4.0,
  6.6 and 8.9):

  | features | `ewridge`, `half_life = inf` | `ewridge`, `half_life = 1e9` | ratio | `lasso` (4 penalties), `inf` | `lasso`, 500 |
  |---|---|---|---|---|---|
  | 5 | 1.85 | 0.72 | 2.6 | 2.62 | 0.98 |
  | 20 | 3.68 | 1.08 | 3.4 | 9.03 | 2.15 |
  | 50 | 11.1 | 1.99 | 5.6 | 26.1 | 6.05 |
  | 100 | 60.0 | 6.51 | 9.2 | 152 | 38.8 |

  For scale, `rls`, which is exact on every row, costs 0.57, 0.97, 2.48 and 8.74 at the same
  widths: a quarter and a seventh of `ewridge`'s every-row default at 50 and 100 features.

  `s9_inf_vs_long.py`, newest build, 20,000 rows: `half_life = inf` against `1e9` gives
  out-of-sample mean squared errors of 1.01644 and 1.01645 at 5 features and 1.01863 and 1.01856 at
  30, the same rows served. The same script at `half_life = 500`, default schedule against
  `solve_every = 0`, rows 3,000 on: the prediction differs by a median of 0.05 of its standard
  error, a 99th percentile of 0.40, and by more than 0.1 on 28.5% of rows (29.7% at 30 features);
  the error is 1.01162 against 1.01144, that is 4% more estimation variance at 5 features and 1%
  at 30.
- **How it got here:** the every-row default under no decay preserves bit parity with least
  squares on every row, which the documentation advertises; the weight schedule came as a speed
  default for decayed fits. The rule the owner set on 2026-11-20 for output-moving speed changes,
  with the yardstick accepted on 2026-11-29, calls a loss under about 1e-3 of a standard error
  cosmetic, one above about 0.1 a correctness matter, and leaves the range between to the owner.
  Read on that yardstick the schedule sits in the owner's range at its median (0.05) and past the
  upper mark on more than a quarter of rows, and the docstring's account of it ("slightly older
  coefficients") gives no size by which to decide.
- **Since:** the build of 2026-12-13 (timings and outputs); not run on older builds.
- **A better answer:** one schedule for both, by default the weight rule, with `solve_every = 0`
  the documented way to ask for every row; and state the measured size of the schedule's effect in
  the docstring. For predictions between solves an exact and cheap middle way exists: keep the
  Cholesky factor from the last solve and apply rank-one updates (`O(k^2)` a row), which gives the
  every-row answer at the Gram update's own order of cost.
- **Checked:** run (newest build; timings also on the build of 2026-12-13).

<a id="slv-07"></a>
#### SLV-07: the default gate's promise of `sqrt(2)` is missed by 15% to 25% on persistent or skewed features

- **Kind:** theory
- **Severity:** Low. The first served predictions carry 1.6 to 1.8 noise sds where the bound says
  at most 1.41; on 30 persistent features the excess lasts 30 rows.
- **Where:** `crates/rheon-core/src/ewridge/inflation.rs:99-118` (the bound reads `edf` and Kish's
  size only); `python/rheon/_spec.py:2144-2147`.
- **What happens:** `sqrt(1 + edf / (n - edf - 1))` is the expected out-of-sample inflation when
  the next row's features are drawn like the rows already seen. A persistent feature has moved on
  by the next row and a skewed one has rare large values, so the next row sits further from the
  sample than the sample's own spread says.
- **Evidence:** `s2_first_served.py` and `s14_clock_persist.py`, newest build, 400 groups, unit
  noise, half-life 500; rms of `pred - y` at the first served row and later:

  | features | first served | +4 | +10 | +30 | +100 |
  |---|---|---|---|---|---|
  | 10 Gaussian | 1.34 | 1.34 | 1.25 | 1.19 | |
  | 10 lognormal | 1.74 | 1.45 | 1.40 | 1.28 | |
  | 10 AR(1), 0.98 | 1.59 | 1.50 | 1.39 | 1.18 | 1.19 |
  | 30 AR(1), 0.98 | 1.68 | 1.69 | 1.60 | 1.57 | 1.35 |
  | 30 random walks | 1.68 | 1.70 | 1.60 | 1.61 | 1.36 |

- **Since:** the build of 2026-12-13 gives the same numbers; not run on older builds.
- **A better answer:** the row's own leverage `z'(n C)^-1 z` is the exact inflation for the row
  about to be predicted and is what the window path already reads; a gate on
  `max(bound, sqrt(1 + h(x)))` keeps the bound's stability and withholds the rows that are outside
  the sample.
- **Checked:** run (newest build and the build of 2026-12-13, equal).

<a id="slv-08"></a>
#### SLV-08: since `se_coef` moved to the deflated scale it under-reads under unequal weights through warm-up, to 0.4 to 0.8 of the coefficient's true spread, where it over-read before

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A standard error that is too small by up to 2.4 times, under heavy-tailed
  row weights (trade sizes, volumes), on rows where `coef` and `se_coef` are emitted although the
  predictions are still withheld; an over-read became an under-read.
- **Where:** `crates/rheon-core/src/ewridge/warmup.rs:13` (the deflator
  `eps^2 = 1 + p / (n_kish - p - 1)` on each folded squared error); `python/rheon/_spec.py`, the shared `emit_se_coef` entry ("uses
  the deflated noise scale `s = sqrt(S)`").
- **What happens:** the earlier review's RDG-02 showed that the deflator divides by more than the
  truth under unequal weights, because the equal-weight count form at Kish's size overstates the
  mean leverage, so `sigma` reads low. Its RDG-03 showed `se_coef` reading high because it used
  the predictive scale. The answer to RDG-03 put `se_coef` on the deflated scale; RDG-02 was not
  answered, so `se_coef` now inherits the low reading in full.
- **Evidence:** `earlier/rdg_sigma.py` (the earlier review's script, unchanged), ten features, unit
  noise, no decay, lognormal weights with sigma 1.5, 2,000 streams; mean `se_coef` of the first
  slope over the standard deviation of that coefficient across the streams:

  | row | Kish's size, about | share of streams served | build of 2026-12-13 | newest build |
  |---|---|---|---|---|
  | 23 | 2.4 | 0.00 | 1.69 | 0.55 |
  | 30 | 3.2 | 0.00 | 1.21 | 0.41 |
  | 45 | 4.7 | 0.00 | 1.39 | 0.59 |
  | 80 | 8.4 | 0.21 | 1.48 | 0.81 |
  | 160 | 17 | 0.71 | 1.47 | 1.00 |
  | 400 | 42 | 0.94 | 1.32 | 1.12 |

  `sigma` itself is as RDG-02 left it: median 0.926 against a realised error of 1.190 at row 80
  (rms `zscore` 1.318), 0.963 against 1.084 at row 400 (1.140), the same numbers on both builds.
  With milder weights (lognormal sigma 1, five features, `s7_sigma_se.py`) the newest build reads
  0.82 at row 20, 0.96 at row 40 and 1.06 to 1.09 from row 100 on. At equal weights the newest
  build is right (0.97 to 1.03 at every row).
- **How it got here:** two findings on one quantity, answered one at a time: the deflation
  (2026-12-12), then RDG-02 and RDG-03 filed together on 2026-12-13, then RDG-03's answer alone.
- **Since:** the newest build; the build of 2026-12-13 over-reads instead.
- **A better answer:** RDG-02's: deflate each folded error by its own `1 + h_t` from the factor,
  which is exact under any weights and any ridge, and withhold `se_coef` (or mark it) while Kish's
  size is below the number of unknowns, where no residual scale is identified.
- **Checked:** run (newest build and the build of 2026-12-13).
- **The lead's note:** Also filed as [OUT-08](CROSS-CUTTING.md#out-08); counted once, here. The second run: [confirmed](VERIFICATION.md#v-slv-08). What decides the reading is Kish's size against the number of unknowns `p`: the ratio is about 0.45 to 0.65 while Kish's size is near `p`, 0.75 to 0.9 at two to three times `p`, and within 5% from four to five times `p`. The inference area's "not reproduced" for the same lead was run where Kish's size is already four times `p`, and is too broad. Under true precision weights (noise variance inversely proportional to the weight) the newest build's `se_coef` over-reads instead, by 1.14 at row 80 and 2.14 at row 400. The lead ran the second run's script under the 2.2.0 build as well: the same figures (0.53 and 0.42 at row 30, 0.84 and 0.85 at row 80), so this is in the release; the change that brought it is of 2026-12-13.

### Earlier findings rechecked (SLV)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| EWR-01 | fixed | run, `earlier/first_served.py`, builds of 2026-12-13 and newest | first served error 1.38 to 1.45 noise sds (was 3.0 to 5.9); but see [SLV-07](#slv-07) for persistent features |
| RUN-01 | fixed | run, same script | `half_life = inf`, 10 features: first served at row 23, 1.45 (was row 11, 25.3) |
| EWR-02 | fixed | run, `earlier/lead_ridge.py` | default fit unchanged down to feature scale 1e-4; the same defect stands in `rls` ([SLV-01](#slv-01)) |
| STR-01, STR-02 | fixed | run, `earlier/str01_grid.py` | the selected prediction's mean squared error exceeds the best fixed half-life's by (1.9 +- 2.0)e-4, four seeds; the averaged prediction is at -4.0e-4 |
| LIN-02 | fixed for `ewridge` | run, `earlier/lin02_sandwich.py` | robust se over the Monte Carlo sd 1.00 to 1.08 at every ridge from 1e-6 to 3; the model-based `se_coef` reads 1.6 to 2.4 times the Monte Carlo sd at ridge 0.3 to 3, which the docstring states ("conservative, omitting the ridge sandwich") |
| LIN-05 | stands | run | refiled with a run as [SLV-03](#slv-03) |
| RDG-03 | fixed for `ewridge` at equal weights; over-corrected under unequal weights; stands in `rls` | run, `s7_sigma_se.py`, `earlier/rdg_sigma.py` | `ewridge` `se_coef` over Monte Carlo sd 0.97 to 1.03 at equal weights (was 1.17 at row 20 on the build of 2026-12-13); 0.41 to 0.81 under lognormal(1.5) weights ([SLV-08](#slv-08)); `rls` 1.14 to 1.50 ([SLV-04](#slv-04)) |
| RDG-01, RDG-06 | not rechecked | | `quantile` and `huber`: outside these models. `lasso`'s share of RDG-06's shape is fixed: weights times 1e-6 serve as weights times 1 (`s5_lasso_sklearn.py`; on the build of 2026-12-13 every row was withheld) |
| RDG-02 | stands | run, `earlier/rdg_sigma.py` | lognormal(1.5) weights: `sigma` median 0.926 against a realised 1.190 at row 80, the numbers of the build of 2026-12-13 to the digit; now also carried into `se_coef` ([SLV-08](#slv-08)) |
| RDG-04 | stands | run, `earlier/rdg_gate_decay.py` and `earlier/rdg_sigma.py` | ten features at a half-life of 6 or 7 rows: the default serves no row at all (Kish's size 17 to 20 against the bound's 23) while the same fit with the gate off realises 1.33 and 1.28 noise sds, under `sqrt(2)`; a notice says so. Under lognormal(1.5) weights 79% of streams are still withheld at row 80 and 29% at row 160, while the served ones read 1.19 and 1.14 |
| GRD-01 | stands | run, `earlier/grid_catchup.py` | ridge grid under `half_life = inf`: the selected prediction's excess mean squared error over the noise in rows 300 to 1,000 is 0.195 +- 0.064 against 0.028 for the slot that is best in the end (24 seeds), identical to the build of 2026-12-13 |
| EWR-03 | stands at `ridge = 0` or a negligible ridge; not at the default | run, `earlier/ewr03_jitter.py` and `s11_bounds.py` | at `ridge = 1e-12`, scales 1e4 and 1e-4: slope on the small-scale feature 1.481 against 10,000, residual rms 1.1152, and half the rows withheld as `ill_conditioned`, as on the build of 2026-12-13; a support notice now names the column. At the default ridge the slope is 9,927 |

### Checked and found sound (SLV)

- `ewridge` at its defaults equals the closed-form exponentially weighted ridge with the relative
  ridge (`ref.py`) on thirty streams (plain, mixed units from 1e-4 to 1e3, correlation 0.9,
  Student-t noise with outliers, 30 features; unit, lognormal and 30%-zero weights; half-life 500
  and infinite): with `solve_every = 0` the largest difference is 4e-11 of a prediction's standard
  error (`s1_defaults.py`). A row of weight 0 moves no clock: the reference matches only when it
  does not decay on such rows.
- Share withheld at the defaults: 0.4% to 0.8% of a 3,000-row stream at 5 features, 2.1% to 4.4%
  at 30; in every case `above_max_error_inflation` and only before the first served row
  (`s1_defaults.py`). In groups of 78 to 240 rows the share is 8% to 27% (`s2_first_served.py`),
  which is the gate's first `2 k + 4` rows or so and not a stack of gates.
- Decay on a clock with overnight and weekend gaps (`s14_clock_persist.py`): equal to the closed
  form with `0.5^(min(dt, gap_cap) / half_life)` to 3e-12 of a standard error, with `gap_cap`
  above every gap and at 3,600 s. After the weekends at a six-hour half-life the gate withholds 20
  rows in all, correctly: the old weight is 5e-4 of what it was.
- Box bounds, a simplex (`coef_min = 0`, `coef_sum = 1`) and equality constraints `(R, r)` against
  scipy (`SLSQP`, `lsq_linear`) and the KKT system, on plain, mixed-unit, correlated (0.95) and
  small-target streams: objectives equal to ten digits, coefficients within 4e-4 of a standard
  error (7e-3 in one simplex case on a target of scale 1e-4), no solve failures
  (`s8_constraints.py`).
- `lasso` and the elastic net where the descent converges: equal to scikit-learn's `ElasticNet`
  to 5e-11 of a standard error, with mixed units, lognormal weights and weights times 1e-6
  (`s5_lasso_sklearn.py`); `penalty_selected` agrees with the lowest cumulative out-of-sample error
  of the served predictions on 99.3% to 99.8% of rows.
- Two targets, the second null on 30% of rows (`target_gaps="own_rows"`, half-life 300): each
  equals the closed form on its own rows to 1.5e-13 of a standard error, and rows with a null
  target are predicted (`s19_target_gaps.py`).
- `ewridge(evidence=True)` without decay against scikit-learn's `BayesianRidge` on plain,
  mixed-unit and correlated streams: slopes within 4e-5 to 4e-4 of a standard error, the last
  row's `pred_std` 1.01561 against 1.01493 (`s20_evidence.py`).
- `rls` at unit weights equals its stated recursion (prior fading with the sums) to 4e-13 of a
  standard error, and equals `ewridge(ridge=1, ridge_scale="sum")` to 1e-12
  (`s18_sum_parity.py`); `ewridge(standardize=True, ridge=r)` equals `(Corr + r I)^-1` on
  standardized features to 2e-15 (`s16_rls_std_closed.py`).
- Boundaries at the defaults (`s11_bounds.py`): a constant column gets coefficient 0 and a notice
  in `ewridge`; an exact duplicate splits its slope evenly; a near-duplicate (noise 1e-3) gives
  the least-squares pair, large and opposite, as it should; a feature at level 1e6 and a target at
  level 1e6 leave `ewridge`'s fit and error unchanged (0.9155 in each case).

### Leads not confirmed (SLV)

- `rls` under lognormal weights and a half-life of 200 differs from the recursion with the prior
  re-sized on every row by up to 9e-3 of a rough standard error, above 1e-3 on 18% of served rows
  (`s16_rls_std_closed.py`); the module's stated tolerance for the lazy re-size is 0.001. The
  reference's reading of the mean weight `m` was not checked against the code, so this may be the
  reference. Cosmetic in size either way.
- `ewridge`'s `se_coef` under lognormal weights reads 1.06 to 1.09 of the Monte Carlo sd from row
  100 on (`s7_sigma_se.py`), where unit weights give 1.00 to 1.03; four to five Monte Carlo
  standard errors, so probably real, cause not found.
- `rls` withholds on the bound gate and still raises no notice when its prior dominates; whether
  `emit_error_inflation` shows the prior's share was not run.
- `prior_from`, `prior_weight`, a column `coef_prior`, `window_size`,
  `feature_sets`, GRD-02 to GRD-04, RDG-05, RUN-02, STR-03 to STR-05, EWR-04, LIN-01, LIN-03,
  LIN-04, LIN-06 and LIN-07 were not re-run here.

<a id="area-rob"></a>
## Robust regression: `huber`, `quantile`, `expectile` (ROB)

### Coverage (ROB)

Read: `crates/rheon-core/src/robust.rs` (the module account, the row step `step_row_into`, `row_update`,
the band's scales and the warm-up/`leans` logic in full; the solve and the state loader skimmed),
`robust/quantile_refit.rs` (the account and the pass kinds), `robust/bread_penalty.rs` (whole),
`stats/signed.rs` (the layout, the bucket grid, `add_scaled`; the window tracking skimmed),
`huber_refit.rs` (`try_settled`, `m_rho`), `expectile.rs` (the module account only),
`docs/models/regression.md` (the three models), `docs/explanation/robust-scale.md`, the builders'
docstrings in `python/rheon/_spec_robust.py`, the changelog entries after 2026-12-13 that name
`quantile`, and `git log` on the area's files. `held_median.rs` was not read.

Run: under the newest build (`bf97942`), the build of 2026-12-13 (`2e0494b`) and, for one script,
the build of 2026-12-11; the 2.2.0 build was not available while this was written. Scripts (all in
the scratch folder): `cov.py`, `cov_eps.py`, `gap.py`, `jumps.py` (coverage of `quantile` under a
half-life), `refqr.py`, `refqr10.py` (an exact exponentially weighted quantile regression by linear
programming, the reference), `emul.py`, `emul10.py` (a numpy emulation of the documented recursion,
to attribute), `early.py`, `early2.py` (coverage by row index from the first row), `qr_batch.py`
(against statsmodels' `QuantReg` without decay), `huber_cap.py` (against statsmodels' `RLM`),
`hub_eff.py` (`huber` against `ewridge` and the truth), `expct.py`, `expct20.py` (against a direct
asymmetric least-squares fit), `rules.py` (chunks, weight 0, units), `timing.py`, and four scripts
of the earlier rounds rerun unchanged (`old/`). Not covered: saved states and their continuation,
`feature_sets`, `ridge_scale="sum"`, the redescending norms, the span refits, `sgd`'s robust losses.

### How this area got here (ROB)

`robust.rs` dates from 2026-08-30 and has been changed in 141 commits (56 of them in October, 33 in
December). The quantile fit's history is a sequence of repairs to one recursion. An IRLS secant
weight was replaced by a Newton step on a uniformly smoothed check loss (review of 2026-09-12). A
warm-up of least-squares rows was added, and then a second condition on it: whenever the band holds
under one row a coefficient, rows are taken as plain least-squares rows "until the band holds rows
again" (after the second review of 2026-09-15, which had moved the warm-up off the band's weight), with the recorded reasoning that a band kept at a share of the
sample "is never near one row in steady state, so the warm-up's bias does not return". A cap on each
outside row's step followed (2026-09-26, widened to the full leverage on 2026-10-05). The scale of
the band moved from the residual RMS to the median of `|e|` (schema 64), a one-time refit of the
first 500 rows was added (plan entry 278), the default ridge became relative to each column's
variance (2026-12-13) with a repair the same day for a column with no support in the band, and the
default output floor moved to Kish's size (plan entry 753, 2026-12-15). On 2026-12-22 (plan entry
821, after 2.2.0, so in no release yet) the band was redefined: the scale became the *centred* MAD
read from a new signed sketch, the fixed floor `quantile_eps=0.2` was replaced by a vanishing rate
`((k + ln n)/n)^0.4` over Kish's size, and each row's Newton equation was divided by `2 w_h`.

The sum of these is good where the last change was measured (long undecayed streams: within about
one standard error of `QuantReg` at 20,000 rows, see "Checked and found sound") and worse than
before where it was not: at tail levels under a half-life. Up to 2.2.0 the band at a tail level was
drawn in an uncentred scale that reads about 3.5 noise deviations at the 0.99 level, so the band was
several times wider than intended, always full, biased upward, and the least-squares fallback never
fired. The centred scale removed that accidental width; the fallback written in September for
another failure (a fit left behind by a row at the input bound) now fires in steady state and pulls
tail fits toward the conditional mean ([ROB-01](#rob-01)).

A second effect of the sum is older and reaches every level but the median. The fit is served from
one row a coefficient, its first rows are least-squares rows, and the only repair of what they
leave in the sums is the refit at row 500. When `huber`'s refit became adaptive on 2026-12-15,
`quantile` was kept at its fixed count so that a constant added to the target moves later
predictions only in their last places. The price is that for a group's first 500 rows the line
served is well inside the level asked ([ROB-02](#rob-02)), on every build checked.

`huber` gained the MAD scale (plan entry 271), the refit of the first rows (plan entry 278) and, on
2026-12-15, an adaptive refit that commits when leverages and a split-sample agreement test settle
(plan entry 751). On the documentation's own contaminated stream the adaptive default reproduces the
fixed 500-row refit it replaced (`huber_cap.py`). `expectile` is the youngest (2026-11-21, 39
commits) and carries the same adaptive refit with a replay test (plan entry 815).

### Findings (ROB)

<a id="rob-01"></a>
#### ROB-01: Under a half-life, a tail `quantile` is pulled toward the mean by its least-squares fallback rows: the 0.99 level is breached 2 to 4 times as often as asked, and about twice as often as the exact decayed fit

- **Kind:** theory, accumulated decision
- **Severity:** High. A default configuration (a tail level with a half-life of 50 to 250 rows, the
  ordinary shape of a rolling value-at-risk line) is silently and systematically too close to the
  centre; the coverage shortfall against the exact decayed estimator is 6 standard errors of the
  measurement, and the 2026-12-13 build did not have it.
- **Where:** `crates/rheon-core/src/robust.rs:4473-4489` (`leans`: `warm_done && aged_rows >= k`),
  `:2407-2413` (the row taken as `Fit { w: weight, target: yj }` when the fit does not lean),
  `:296-304` (`quantile_width`), `:2248-2256` (the centred scale), `:79-82` (the recorded reasoning). Builder: `rp.spec.quantile` at its
  defaults with `half_life=`.
- **What happens:** The band's half-width is `h = s * ((k + ln n)/n)^0.4`, `s` the centred MAD
  scale and `n` Kish's size, which a half-life caps (289 at a half-life of 100 rows). The band's share
  of the rows is `2 h f(q)`, `f` the noise density at the fitted quantile: at the 0.99 level of
  normal noise with two features and a half-life of 100, `2 * 0.246 * 0.0267 = 1.3%`, that is 3.8
  Kish rows against 3 coefficients; at a half-life of 50, 2.4 rows; with `t(3)` noise under 1 row.
  Whenever the count falls under one row a coefficient the next row is taken as an ordinary
  least-squares row: weight `w`, target `y` itself. At a tail level almost every such row lies far
  on the centre's side of the fit (2.3 deviations below a 0.99 line), and its pull is its whole
  residual, where a Newton row's pull is bounded by `tau` or `1 - tau` times the scale. A fallback
  row is rare (0.09% to 0.33% of rows in the emulation) but each outweighs a hundred ordinary rows, so
  the fitted line settles well inside the quantile.
- **Evidence:** `cov.py`: 40 streams of 4,000 rows, `y = 1 + x1 - x2 + e`, default
  `rp.spec.quantile(..., half_life=hl)` on a regular clock; share of out-of-sample rows with
  `y < pred` after a burn-in. `refqr.py`: the exact minimiser of the exponentially weighted check
  loss over the same streams' past rows (scipy HiGHS), scored on the next row at 2,000 random
  checkpoints (binomial standard error 0.0022). "Breach" is `1 - coverage`.

  | noise, features, level, half-life | newest build | exact decayed fit (binomial se) | build of 2026-12-13 | breach: newest / exact / asked |
  |---|---:|---:|---:|---|
  | normal, 2, 0.99, 50 | 0.9667 | 0.9810 (0.002) | 0.9907 | 3.3% / 1.9% / 1% |
  | normal, 2, 0.99, 100 | 0.9775 | 0.9830 (0.002) | 0.9914 | 2.3% / 1.7% / 1% |
  | normal, 2, 0.99, 250 | 0.9855 | 0.9883 (0.004) | 0.9929 | 1.5% / 1.2% / 1% |
  | normal, 2, 0.01, 100 | 0.0221 | 0.0160 (0.002) | 0.0089 | 2.2% / 1.6% / 1% |
  | `t(3)`, 2, 0.99, 50 | 0.9563 | 0.9855 (0.002) | 0.9810 | 4.4% / 1.5% / 1% |
  | `t(3)`, 2, 0.99, 100 | 0.9704 | 0.9825 (0.002) | 0.9839 | 3.0% / 1.8% / 1% |
  | `t(3)`, 2, 0.99, 250 | 0.9805 | 0.9950 (0.004) | 0.9889 | 2.0% / 0.5% / 1% |
  | `t(3)`, 2, 0.95, 100 | 0.9379 | 0.9500 (0.005) | 0.9471 | 6.2% / 5.0% / 5% |
  | normal, 10, 0.99, 100 | 0.9576 | 0.9750 (0.005) | 0.9951 | 4.2% / 2.5% / 1% |
  | normal, 10, 0.99, 250 | 0.9744 | 0.9844 (0.006) | 0.9924 | 2.6% / 1.6% / 1% |
  | normal, 10, 0.95, 100 | 0.9212 | 0.9271 (0.010) | 0.9571 | no difference from exact |
  | normal, 2, 0.95, 100 | 0.9434 | 0.9460 (0.005) | 0.9518 | no difference from exact |
  | normal, 2, 0.9, 50 | 0.8884 | 0.8780 (0.007) | 0.8997 | no shortfall |

  The standard error of the library's pooled coverage, from the spread over streams, is 0.0003 to
  0.0006. The gap to the exact fit is 6.5 and 2.5 of the reference's standard errors at normal
  noise and half-lives 50 and 100, 13, 5.5 and 3.6 on `t(3)` at 50, 100 and 250, 3.9 and 1.8 at ten
  features; at normal noise and a half-life of 250 it is inside the reference's error. Mean intercept at normal, 0.99, half-life 50: newest 3.03, exact 3.20, truth 3.33;
  at `t(3)`, 0.99, half-life 100: newest 3.05, exact 3.69, truth 3.62. The exact fit's own
  shortfall against the level asked (1.7% for 1%) is what a memory of 289 Kish rows can give and is
  not the library's doing; the comparison that counts is the first two columns.

  The same mechanism after a clock gap, on stationary data (`gap.py`: sessions of 390 one-minute
  rows, `half_life` two hours, `gap_cap` four hours, so a night ages the fit by two half-lives):
  at the 0.99 level coverage by position in the session reads 0.978 (rows 0 to 4), 0.962 (5 to 14),
  0.948 (15 to 39), 0.957 (40 to 99) and 0.975 (100 to 389), where the same fit with `gap_cap` one
  minute (no ageing across the night) reads 0.980 to 0.982 throughout. By the same reading a night ages the
  band's weight under a row a coefficient and the next rows are taken as least-squares rows; the
  line is then breached on 4% to 5% of rows through the first hour and a half of every session. Without decay the mechanism is mild but visible at 0.99 on heavy tails, where
  the band holds under three rows until several thousand rows are in: against statsmodels'
  `QuantReg` the intercept reads 0.64 standard errors low on average over 12 seeds at 2,000 and at
  20,000 rows (`qr_batch.py`, `t(4)`; worst seed 3.3).

  The fallback rows can be seen in the library itself (`jumps.py`: the same streams, `solve_every=0`,
  the one-row change of the intercept after the burn-in). At 0.99 and a half-life of 50, 439 of
  136,000 rows (0.32%) drop the intercept by more than 0.1 in one step, by 0.53 noise deviations on
  average, and account for 31% of all its downward movement; the other rows below the line move it
  by 0.003 at the median. At a half-life of 100: 138 rows (0.10%), mean drop 0.43, 16% of the
  downward movement. At the 0.95 level and a half-life of 50: 13 rows (0.01%). A row below a 0.99
  line is one of the 99% the line is meant to leave below it; its proper pull is 0.01 of a scale
  over the band's weight. The shares match the emulation's fallback shares (0.33%, 0.09%, 0.01%).

  Attribution, `emul.py`: a numpy emulation of the documented recursion (solve on every row, the
  scale held at its true value) reproduces the library within 0.003 (variant A: 0.9642, 0.9778,
  0.9356, 0.9853, 0.8888 against the library's 0.9667, 0.9775, 0.9355, 0.9855, 0.8884 at the five
  normal cells). Changing one rule at a time at normal, 0.99:

  | variant | half-life 50 | half-life 100 | `t(3)`, 100 |
  |---|---:|---:|---:|
  | A: as the library | 0.9642 | 0.9778 | 0.9623 |
  | C: no fallback (Newton or nudge whatever the band holds), cap kept | 0.9739 | 0.9803 | 0.9704 |
  | E: the fallback row taken as the majorizer's row, cap kept | 0.9774 | 0.9812 | 0.9798 |
  | F: E without the cap on a nudge | 0.9802 | 0.9827 | 0.9833 |
  | exact decayed fit (`refqr.py`) | 0.9810 | 0.9830 | 0.9825 |

  So the least-squares row accounts for most of the gap and the step cap for a smaller part (the
  cap shortens only the rare large upward nudges at a tail, never the many small downward ones, so
  it too leans toward the centre; without both guards and without a replacement, variant D, the
  emulation diverges, so the guards are needed in some form). At levels where the band stays full
  (0.9, and 0.95 at two features) all variants agree and nothing is lost.
  `cov_eps.py` confirms that the band is the lever in the library itself: at normal, 0.99,
  half-life 50, `quantile_eps=0.5` reads 0.9780 and `1.0` reads 0.9924 (that one by smoothing bias:
  intercept 3.55 against 3.33); `solve_every=0` and `quantile_refit_rows=0` change nothing.
- **How it got here:** (1) After the second review of 2026-09-15 (the module's account gives no
  later date): the warm-up's least-squares row is reused
  whenever the band holds under a row a coefficient, to rebuild a fit that a row at the input bound
  had left behind; the module account argues the band "is never near one row in steady state". That
  held while the band was drawn in the median of `|e|`, which at a tail level is the distance to the
  centre (about 3.5 scales at 0.99), not the spread. (2) Plan entry 821, 2026-12-22: the centred
  scale and the vanishing rate, measured on undecayed streams of 20,000 and 80,000 rows at the 0.9
  level, where the change is a clear gain. Under a half-life `n` does not grow, the band at a tail
  is now the intended fraction of the spread, it holds a few rows, and guard (1) fires in steady
  state. Neither step is wrong alone. The tests that hold the area (the skewed golden, the
  `QuantReg` comparison) are undecayed or at 0.5 and 0.9.
- **Since:** the newest build only (the commit of 2026-12-22); the build of 2026-12-13 over-covers
  instead (0.9907 to 0.9951, intercept 0.1 to 0.5 high, the old band's smoothing bias). No release
  carries it yet.
- **A better answer:** Keep the guard, change the row it takes. A band short of rows needs
  curvature, not the row's raw target: take the majorizer's row the refit already uses in this
  case (`quantile_refit.rs`, `Pass::Majorize`): weight `w / (2 w_h)`, target
  `pred + 2 h psi_h(r)` with `2 h psi_h(r) = clip(r + 2h(tau - 1/2), 2h(tau - 1), 2h tau)`. Its pull
  is bounded like every other row's, it adds the curvature the guard wants, and it is the same
  formula as the in-band row where the row is inside the band. In the emulation it recovers the
  exact decayed fit's coverage to within 0.002 to 0.004 (variants E and F). The September failure it
  must still cover (a fit stranded by a row at the input bound) is rebuilt by the same rows, since
  each moves the prediction toward its row by up to the band's width. Separately, floor the band
  under a half-life so that it holds a few rows a coefficient at the asked level, for example
  `w_h >= c k / (n * 2 * min(tau, 1 - tau) * 2.5)`, or report through `withheld_reason`/a notice
  that the level asked is beyond what the memory supports (at a half-life of 50 rows a 0.99 line
  rests on 1.4 Kish rows above it). Add a coverage test under a half-life at 0.95 and 0.99 against
  an exact weighted reference.
- **Checked:** run (newest build and the build of 2026-12-13); the attribution by emulation, not
  by a changed build.
- **The lead's note:** Also filed as [OUT-06](CROSS-CUTTING.md#out-06); counted once, here. The second run: [confirmed](VERIFICATION.md#v-rob-01). Against the exact decayed estimator the excess is 1.6 to 2.1 times, depending on the noise and the half-life. The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), part (c) of `lead_units_clock.py`: over rows 5,000 on, the 0.99 line is breached on 1.31%, 2.45% and 3.84% of rows at half-lives of 500, 100 and 50 under the newest build, and on 0.67%, 0.79% and 0.84% under the build of 2026-12-13 (0.67% at 500 under the 2.2.0 build). On `main` only, in no release.

<a id="rob-02"></a>
#### ROB-02: A default `quantile` serves the conditional mean on its first rows and reaches its level only at the 500-row refit: in a group's first 500 rows the 0.99 line is breached 5% to 14% of the time

- **Kind:** implementation, accumulated decision
- **Severity:** High. At the defaults, on clean normal data, every group's first 500 rows carry a
  tail line that is 2 to 3 times as often breached as the exact fit of the same rows, and nothing in
  `withheld_reason` or the warnings says so; groups shorter than 500 rows never get the repaired fit.
- **Where:** `crates/rheon-core/src/huber_refit.rs:146-160` (`DEFAULT_REFIT_ROWS = 500`, the count a
  `quantile` spec keeps), `crates/rheon-core/src/robust.rs:2407-2413` and `:4484-4489` (the warm-up's
  least-squares rows), `crates/rheon-polars/src/stream/model_cfgs.rs:2122-2141` (the default, and `quantile` kept at its count). Builder
  keyword: `quantile_refit_rows` (default `max(500, 10 * features)`).
- **What happens:** The fit is served from its fourth row (one row a coefficient). Its first rows
  are least-squares rows, so the first predictions are the conditional mean under the name of the
  quantile (coverage 0.49 at any level). After the warm-up each row moves the fit by one bounded
  Newton term, but the warm-up's rows, and every row scored inside a band drawn around the early
  fit, stay in the sums at full weight (no decay) and hold the line near the mean. The one repair
  is the refit of the first rows, and it runs once, at row 500.
- **Evidence:** `early2.py`: 600 groups of 700 rows, `y = 1 + x1 - x2 + e`, normal noise, default
  `rp.spec.quantile(..., half_life=inf)`; share of rows with `y < pred` by row index. Reference:
  the exact quantile regression of the rows before row `i` (linear programme), scored on row `i`,
  300 groups (150 at rows 400 and 600).

  | rows | 3-7 | 8-19 | 20-39 | 40-79 | 80-159 | 160-319 | 320-499 | 500-699 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 0.9, default | 0.491 | 0.604 | 0.738 | 0.802 | 0.845 | 0.868 | 0.881 | 0.898 |
  | 0.9, `quantile_refit_rows=30` | 0.491 | 0.604 | 0.797 | 0.884 | 0.890 | 0.894 | 0.897 | 0.897 |
  | 0.9, exact fit at row | (10) 0.733 | | (30) 0.870 | (60) 0.893 | (120) 0.913 | (240) 0.887 | (400) 0.900 | (600) 0.907 |
  | 0.99, default | 0.491 | 0.627 | 0.783 | 0.861 | 0.910 | 0.938 | 0.954 | 0.988 |
  | 0.99, `quantile_refit_rows=30` | 0.491 | 0.627 | 0.858 | 0.968 | 0.976 | 0.980 | 0.983 | 0.984 |
  | 0.99, exact fit at row | (10) 0.733 | | (30) 0.913 | (60) 0.947 | (120) 0.963 | (240) 0.973 | (400) 0.993 | (600) 0.980 |

  The exact fit's binomial standard error is 0.017 at the 0.9 level and 0.006 at 0.99 (0.024 and
  0.008 at rows 400 and 600). At the 0.99 level and rows 80 to 159 the default is breached on 9.0%
  of rows, the exact fit on 3.7% and a refit at 30 rows on 2.4%; at rows 160 to 319, 6.2% against
  2.7% and 2.0%; the gap to the exact fit at row 120 is 9 of its standard errors. At the 0.9 level
  and rows 80 to 159, 15.5% against 8.7% (4 standard errors). With `quantile_refit_rows=0` the
  shortfall is still there at rows 500 to 699 (0.885 and 0.961), so one pass alone does not close
  it within 700 rows. Under `half_life=100` the first 120 rows read the same (`early.py`: 0.854 at
  rows 80 to 119 at the 0.9 level, 0.921 at 0.99). The median is unaffected (0.499 to 0.507
  throughout), which is why a test at 0.5 cannot see this.
  On a wider, heavier-tailed stream (`early3.py`: 300 groups of 700 rows, five features in units
  from 1e-3 to 50, `t(4)` noise) the default 0.05 line is breached on 13.9% of rows 80 to 159, 10.8%
  of rows 160 to 319 and 9.4% of rows 320 to 499, and on 5.4% after the refit; with
  `quantile_refit_rows=60` on 7.2%, 6.6% and 6.3%. Under `half_life=250` the default reads 13.2%,
  9.9% and 8.3%, so a half-life of this length does not shorten it. The 0.95 line mirrors it
  (0.858, 0.888, 0.909 against 0.927, 0.933, 0.940).
- **How it got here:** (1) The warm-up as least-squares rows (review of 2026-09-12 and after), and
  the first prediction at one row a coefficient (plan entry 278: `min_weight` withholds the output
  alone). (2) The refit of the first rows at a fixed 500 (plan entry 278), sized on undecayed
  streams of 8,000 rows by their final coefficients. (3) Plan entry 751 (2026-12-15) made the refit
  adaptive for `huber` and `sgd(loss="huber")`: tried at `max(2k, 16)` rows and at each doubling.
  `quantile` was left at its count, for a recorded reason: over a few dozen rows the Newton passes
  stop at a different pass when a constant is added to the target, and a kept early try would carry
  "hundreds to thousands of units in the last place of the target's level" into later predictions.
  So an equivariance measured in last places of the level was bought with the statistical accuracy
  of the first 500 rows, which is off by tenths of the noise's deviation. The cost was not measured
  because the comparisons of record read final coefficients, not the rows on the way.
- **Since:** every build checked (the build of 2026-12-11 reads 0.834, 0.857, 0.872 at the 0.9 level
  and 0.902, 0.929, 0.948 at 0.99 over rows 80 to 499, `early2.py`).
- **A better answer:** Three parts, each small. (a) Try the refit early and again at doublings, as
  `huber` does, and install each try (the buffer is already held): a refit at 30 rows brings the
  0.99 line to 0.968 by rows 40 to 79. The rounding objection applies to a try that is *kept for
  good*; tries that are each replaced by the next, with the last at 500 as now, leave the final
  state exactly as it is today. (b) Until the first try, do not serve a least-squares fit as a
  quantile: either withhold with a reason, or shift the warm-up's prediction by the residuals'
  empirical `tau` quantile (the buffer holds them), which is exact for a location shift. (c) When
  the refit rebuilds the sums it already drops the warm-up's rows; when no refit is possible (no
  room, wide designs above 100 features, where the default is off) say so in a notice, since the
  line then stays inside its level for thousands of rows.
- **Checked:** run (newest build, the builds of 2026-12-13 and 2026-12-11)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-rob-02). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), part (c) of `lead_units_clock.py`: over rows 80 to 399 the 0.99 line is breached on 3.8% to 5.9% of rows under the newest build and on 2.4% to 6.6% under the build of 2026-12-13, at half-lives of 50 to 500. In the released 2.2.0.

<a id="rob-03"></a>
#### ROB-03: One-pass `expectile` at a tail level under a short half-life sits toward the centre of the exact decayed fit: 0.3 of a standard error on average at 0.99 and a half-life of 100, worst row 2.4

- **Kind:** theory (a documented approximation, larger than documented)
- **Severity:** Low. Systematic in sign, but under half a standard error on average; within the
  documented range at 0.9.
- **Where:** `crates/rheon-core/src/expectile.rs:66-78` (the account of what one pass cannot do);
  `docs/models/regression.md`, `expectile`, "Reference parity" (0.02 to 0.4 of a standard error,
  worst 1.2).
- **What happens:** A row's side (above or below the fit) is judged once, at the fit before it.
  At a tail level the rows above carry `tau / (1 - tau)` times the weight of the rest; a row that
  the later fit would place above but was judged below keeps the small weight, so the errors do
  not cancel and the line sits low at a high level (high at a low one).
- **Evidence:** `expct.py`: 30 streams of 3,000 rows, two features, exponential and `t(4)` noise;
  the library's next-row prediction against a direct fixed-point fit of the same decayed asymmetric
  least squares at 360 checkpoints, in units of the direct fit's sandwich standard deviation of that
  prediction.

  | level, half-life | mean (exp / t4) | rms | worst |
  |---|---:|---:|---:|
  | 0.5, any | 0.000 / 0.000 | 0.000 | 0.00 |
  | 0.9, 100 | -0.07 / -0.08 | 0.10 / 0.12 | 0.50 |
  | 0.99, 100 | -0.31 / -0.30 | 0.49 / 0.50 | 2.45 |
  | 0.99, 500 | -0.10 / -0.12 | 0.17 / 0.19 | 1.05 |
  | 0.99, none | -0.05 / -0.06 | 0.10 / 0.11 | 0.40 |
  | 0.05, 100 | +0.06 / +0.13 | 0.09 / 0.19 | 0.96 |

- **A better answer:** State the sign and the size at 0.99 in the parity note (the documented
  figures are for 0.9). For a tail level under a short half-life, `window_rows` gives the exact
  fit; the notice that the adaptive refit already writes could point there when `tau / (1 - tau)`
  times a row's weight is a material share of Kish's size.
- **Checked:** run (newest build)

<a id="rob-04"></a>
#### ROB-04: A default `expectile` at 20 features warns on an ordinary stream that its refit "filled the room" although its predictions are as close to the exact fit as with sixteen times the room

- **Kind:** accumulated decision, performance
- **Severity:** Low. No output is wrong; an ordinary default run prints a long readiness warning
  and, by the module's account, keeps a sliding buffer until the test passes.
- **Where:** `crates/rheon-core/src/expectile.rs:113-150` (the replay test and the slide);
  defaults `max_state_bytes=262_144` and the replay cut of a quarter of a standard error, jointly
  over all coefficients.
- **What happens:** At 20 features the default room holds about 1,490 rows, 70 a coefficient. The
  replay test (the one-pass fit against the batch fit, jointly over 21 coefficients, at most a
  quarter of a standard error) does not pass inside that room, so the target is counted in
  `refit_at_room` and warned about, although the stream is stationary and its rows carry no order.
- **Evidence:** `expct20.py`: the canonical linear stream, 20 features, `t(4)` noise, 100,000 rows,
  `expectile=0.9`; distance from the direct decayed fit at 12 checkpoints in its standard
  deviations; CPU a row is from one loaded machine and indicative only.

  | setting | half-life 2000: rms gap, warning, ns/row | no decay: rms gap, warning, ns/row |
  |---|---|---|
  | default | 0.065, yes, 4,046 | 0.055, yes, 4,557 |
  | `max_state_bytes` 4 MiB | 0.065, no, 5,664 | 0.059, no, 3,500 |
  | `refit_rows=0` | 0.065, no, 2,960 | 0.268, no, 3,317 |
  | `solve_every=25` | 0.170, yes, 1,906 | 0.064, yes, 1,161 |

  The warning's own text names a label known later for one outcome than another, or few rows a
  coefficient; neither holds here. In `timing.py` on the same machine `ewridge` at 20 features costs 670 to
  1,220 ns/row and `expectile` 3,100 to 3,700, so the default (a solve on every row, as documented)
  is 3 to 5 times a least-squares row.
- **How it got here:** plan entry 815 (2026-12-19) added the replay test for streams whose row
  order tells of their targets; its cut is a joint distance, which grows with the number of
  coefficients, and the room is the byte default every model shares. The entry itself records 2.8,
  1.8, 0.90 and 0.29 at 424 to 3,392 rows on a 106-coefficient design.
- **Since:** the newest build; the build of 2026-12-13 prints no such warning on the same run.
- **A better answer:** Scale the replay's cut with the degrees of freedom (a joint quadratic form
  over `p` coefficients has expectation proportional to `p`), or size the default room in rows a
  coefficient, so that a stationary stream at 20 features commits; keep the warning for a replay
  that fails at a per-coefficient distance.
- **Checked:** run (newest build; the 2026-12-13 build for the warning's absence)

<a id="rob-05"></a>
#### ROB-05: The documentation and the modules' own accounts describe the defaults of two rewrites ago

- **Kind:** accumulated decision (drift between layers)
- **Severity:** Low. Misleads a reader about what the default does; no number is wrong because of it.
- **Where:** `docs/models/regression.md:518` and `:580`; `docs/explanation/robust-scale.md:6`,
  `:126`, `:140`; `crates/rheon-core/src/robust.rs:14-16`, `:61`, `:79-82`;
  `crates/rheon-core/src/robust/quantile_refit.rs:6`, `:24-25`, `:191`.
- **What happens:**
  - `docs/models/regression.md:580` (`huber`, Notes): "By default, `huber_refit_rows` scales at 10
    rows per feature above 50 and disables itself above 100 features", and `:518` "Once a target
    reaches `huber_refit_rows` learned rows"; the default has been the adaptive refit since
    2026-12-15 (the builder's docstring, `python/rheon/_spec_robust.py:113-125`, is right).
  - `docs/explanation/robust-scale.md:126` and `:140`: table columns headed "500 (default)" for
    `huber` and `sgd(loss="huber")`, measured at the fixed count. On the same stream the adaptive
    default now reads the same or slightly better (`huber_cap.py`: at 20% outliers and 20,000 rows 3
    streams past 0.05 against 6), so the tables understate nothing, but they are not the default's.
  - `docs/explanation/robust-scale.md:6`: `quantile` "always sizes its smoothing band" with the
    median of absolute residuals, and the sketch is described as 64 buckets an octave over 16
    octaves; since 2026-12-22 `quantile` reads the centred MAD from a signed sketch of 32 buckets an
    octave over 6 octaves a side.
  - `crates/rheon-core/src/robust.rs:14-16` and `:61` ("`h = quantile_eps * s`", "never narrower
    than `(k/n)^(2/5)`") and `crates/rheon-core/src/robust/quantile_refit.rs:24-25`
    (`s = wmedian(|r|; v)`, `h = s * max(quantile_eps, (k/n)^(2/5))`) state the band and the scale
    of 2.2.0; `quantile_refit.rs:6` and `:191` still speak of and test a warm-up of three rows a
    coefficient where the stream's warm-up has been the variance rule (about two) since 2026-12-02.
  - The claim at `robust.rs:79-82` that the fallback's "bias does not return" is the one [ROB-01](#rob-01)
    shows false.
- **How it got here:** the adaptive refit (2026-12-15) and the band's rewrite (2026-12-22) each
  updated the builder's docstring and the changelog; the guide, the model page's notes and the
  modules' header accounts were written for the fixed count and the uncentred scale and were not
  revisited.
- **A better answer:** correct the five passages; where a table was measured at an option that is
  no longer the default, head it with the option.
- **Checked:** read; `huber_cap.py` run for the tables (newest build and the build of 2026-12-13)

### Earlier findings rechecked (ROB)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| GLM-02 | fixed | run (`rules.py`, `old/rdg_scale.py`, newest build) | Default `huber` and `quantile` predictions are equivariant to 1e-10 of the target's spread under feature units from 1e-5 to 1e5, an offset of 1e4, target times 1e6 and weights times 1e-3. |
| RDG-01 | fixed | run (`old/rdg_sparse_flag.py`, `old/lead_rdg01.py`, newest build against the outputs kept from 2026-12-13) | Largest flag slope 40.86 (was 4.0e6); streams with a slope above 100: 0 of 200 at a flag rate of 0.01 (was 153) and 1 of 200 at 0.05, largest 144 (was 94); rows off by more than 10: 2 and 3 of 159,000 (were 575 and 2,220); the second script reads 38.17 and no row. `quantile` now equals `huber` on this stream. A support notice fires in 100 to 194 of the 200 streams. |
| RDG-06 | fixed | run (`rules.py`, `old/rdg_scale.py`) | With weights times 1e-3 `huber` and `quantile` serve 0.999 of rows, as at weight 1 (was 0.000). |
| LRV-01 | fixed | run (`old/quantile_pen.py`, newest build) | Slopes' `se_coef_hc0` over the spread of the library's coefficients stays at the unpenalized reading as the ridge grows: 1.168, 1.167, 1.163, 1.116, 1.015 at ridge 1e-6 to 1 (were 1.164, 0.986, 0.747, 0.466, 0.255); 1.156 to 1.144 at a noise scale of 5. The fit's shrinkage is still `1/(1 + ridge)`. The unpenalized reading itself is 16% wide (see leads). |
| LRV-04, LRV-02, LRV-03 | not rechecked | | Outside this area's files (the horizon readers). |

### Checked and found sound (ROB)

- `quantile` without decay against statsmodels' `QuantReg` on the same rows (`qr_batch.py`, 12 seeds,
  20,000 rows, two features): at levels 0.05, 0.5 and 0.9 on `t(4)`, exponential and heteroskedastic
  noise the coefficients are within 0.6 of `QuantReg`'s standard error on the worst seed for `t(4)`
  and the heteroskedastic stream and 0.85 for exponential, mean bias at most 0.24; second-half
  out-of-sample coverage 0.4988 to 0.4991, 0.8989 to 0.8997, 0.0491 to 0.0508. The build of
  2026-12-13 read 1.6 to 2.9 standard errors off in the intercept at 0.9 and 21 at the 0.05 level
  of exponential noise, so the rewrite of 2026-12-22 does what its changelog entry says on the
  streams it was measured on.
- `quantile` under a half-life at the median and at 0.9 (`cov.py`): coverage 0.4994 to 0.5021 and
  0.888 to 0.900 at half-lives 50 to 1,000, not below the exact decayed fit.
- `huber` at its defaults against statsmodels' converged `RLM` on the documentation's contaminated
  stream (`huber_cap.py`, 40 seeds): at 5% to 15% one-sided outliers no stream ends more than 0.05
  from `RLM` at 2,000 or 20,000 rows (worst gap 0.021); at 20%, 8 of 40 at 2,000 rows and 3 of 40
  at 20,000. The adaptive default (plan entry 751) matches the fixed 500-row refit it replaced.
- `huber` under a half-life against `ewridge` and the truth (`hub_eff.py`, canonical linear stream,
  five features in mixed units, correlation 0.3): mean squared error of the prediction against the
  true mean is 0.88 to 0.97 of `ewridge`'s on normal noise, 0.5 on `t(3)`, 0.12 to 0.14 at 2% gross
  outliers and 0.03 to 0.04 at 10%; `huber_scale` reads 1.006 and 1.000 on unit normal noise and
  0.66 on unit-variance `t(3)` (its MAD scale is 0.655). `quantile(0.5)` costs 1.49 to 1.66 times
  `ewridge`'s error on normal noise (theory: 1.57).
- `expectile` at 0.5 equals the direct decayed least-squares fit to rounding; at 0.9 it is within
  0.12 of a standard deviation rms of the direct fit at every half-life tried (`expct.py`).
- Chunk invariance (one chunk against 29 uneven chunks: identical to the bit), a weight-0 row
  (dropping the 30% of rows with weight 0 leaves every other output identical), and units, for
  `huber`, `quantile` at 0.5 and 0.95 and `expectile` at 0.9, on a bursty clock with lognormal
  weights and 5% null targets (`rules.py`). 0.9985 of rows served, the first at row 9.
- Session gaps at the median: coverage 0.495 to 0.509 by position in the session (`gap.py`).

### Leads not confirmed (ROB)

- `se_coef_hc0` beside an unpenalized `quantile(0.5)` fit reads 1.16 times the spread of the
  library's own slopes over 600 replications of 600 rows (1.24 at `quantile_eps=0.5`, 1.32 at 1.0;
  `old/quantile_pen.py`). The widening with the band is the density read over a wide band; the 16%
  at the default band is not explained. It was the same on the build of 2026-12-13. Settling it
  needs the sandwich's density estimate read against `1 / (2 f)` on normal noise.
- In `hub_eff.py`, `ewridge` at its defaults has 13% more error against the true mean than `huber`
  on Gaussian noise at a half-life of 200 rows (3% at 2,000), where least squares should not lose;
  `ewridge` also serves its first row at row 14 where `huber` serves at row 7. This points at
  `ewridge`'s defaults (the schedule or the gate), outside this area; a run of `ewridge` with
  `solve_every=0` on the same stream would settle it.
- The cap on a nudge (`robust.rs:4618-4626`) shortens 0.2% to 2.8% of nudges in the emulation, all
  of them the rare large ones on the tail's side, and removing it alone moves coverage by under
  0.003 at two features and 0.005 at ten (`emul.py`, variants A against B, E against F). It leans
  the same way as [ROB-01](#rob-01) but is small; not filed apart.
- The signed sketch's buckets are relative to zero, so at a tail level, where the residuals' median
  sits two to five scales from zero, the centred MAD is read in steps of about 1.6% of that
  distance (4% to 10% of the scale). It feeds only the band's width. Not measured.
- Saved states: a `quantile` state from 2.2.0 or before continues under the new band and scale
  (the changelog gives moves up to 3.2e-2 of `1 + |value|`). Not run: no state from a release was
  to hand in a form this area could load and compare.
- Timing across builds was not settled: on a loaded machine `ewridge` at 20 features read 670 to
  1,220 ns a row within one build, wider than any difference between builds. Within one run
  `quantile` costs 1.4 to 3 times `ewridge`'s row and 1.2 to 1.9 times `huber`'s (`timing.py`).
- `held_median.rs` and the redescending norms (`norm="tukey"` and the others) were not run.
- The 2.2.0 build was not ready, so "since" for [ROB-01](#rob-01) and [ROB-04](#rob-04) rests on the commit dates and on
  the build of 2026-12-13.

<a id="area-flt"></a>
## Filters: `kalman` and `holt` (FLT)

### Coverage (FLT)

Read: `python/rheon/_spec_kalman.py` and `_spec_trend.py` (the builders' text in full);
`crates/rheon-core/src/holt.rs` (header and the step, lines 1-140 and 668-884);
`holt/ets.rs` (the gains only); `kalman/gate.rs` (header) and `kalman/discount.rs` (header and
the decomposition branch); the history of those files. `kalman.rs` itself (5,493 lines),
`nonlinear.rs`, `smooth.rs`, `forms.rs` and `horizons.rs` were not read. Ran 14 scripts (outputs named by build, `.b1` the build of
2026-12-11, `.b4` that of 2026-12-13, `.b6` 2.2.0, `.b5` the newest): `holt`
on seven clocks against the recursion written out and two alternatives (newest build, 2.2.0,
build of 2026-12-11); `holt`'s fixed forms against statsmodels and under weight scaling;
`kalman` under `q` against a numpy textbook filter (row clock, bursty clock, weights, gap
cap); `kalman` at the defaults on drifting coefficients for accuracy, calibration and
withholding (newest build, 2.2.0, build of 2026-12-13); the correlated-feature recheck; and
per-row CPU time by feature count (three builds). Not covered: the extended and unscented
filters, the smoothers, `share_p`, reversion, the square-root form, forecasts at horizons
above 0, saved states, groups.

### How this area got here (FLT)

`holt` began on 2026-08-30 as the textbook recursion on rows. The review of 2026-09-12 turned
each gain into a weighted mean (2026-09-15) so that weights and an infinite half-life mean
something, and plan entry 278 added the line fit's gains for the warm-up; the fixed forms
(seasons, damping, known and heuristic starts) arrived on 2026-11-24 (plan entry 488), built to
equal statsmodels at unit weights on an even clock. Later changes were guards on the far tail
(a step too small to invert, a slope past the largest double) and bookkeeping (Kish's size in
the floor, 2026-12-15). The sum: on an even clock at unit weights `holt` is exactly the
textbook and exactly statsmodels, which is what its tests hold it to; the two things the
library adds to the textbook, a clock and weights, were each carried through the level and
left out of one place, the slope's observation weight ([FLT-01](#flt-01)) and the fixed start's seed
([FLT-04](#flt-04)). The first makes the default model unusable on event timestamps.

`kalman` has been rebuilt more than once in December. The drift charge became `q·d` and the
null-target ageing was repaired after the review of 2026-12-11; the slot-by-slot cap on the
prior gave way to a cap by eigen-direction on 2026-12-13 (KAL-01), which is right and whose
cost was weighed only on settled, full-rank filters ([FLT-03](#flt-03)); and on 2026-12-18, a day after
the 2.2.0 release, plan entries 763 and 792 gave the linear-Gaussian filter `ewridge`'s noise
gate as its default. The filter's arithmetic is sound: under `q` it is the textbook to
rounding, and at the defaults with a sensible half-life it is within 0.6% of the textbook
given the truth, calibrated, scale-free in the features. What the history has laid over it is
a serving rule taken from regression of a still truth and applied to the one model whose
premise is that the truth moves; its verdict is a constant of the spec, and on drifting
streams it withholds the better fit and serves the worse ([FLT-02](#flt-02)). That rule is on `main` and
not yet in a release.

### Findings (FLT)

<a id="flt-01"></a>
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

<a id="flt-02"></a>
#### FLT-02: the default noise gate added to `kalman` after 2.2.0 withholds every row of a fast filter, and on drifting coefficients it withholds the accurate fit and serves the inaccurate one

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults a `coef_half_life` at or below about `0.35·(2·k_total +
  1)` rows gives a stream that is null from the first row to the last (`above_max_error_inflation`),
  where the 2.2.0 release served 99.9% of the same rows; the quantity gated on does not
  include the error a drift filter exists to trade against.
- **Where:** `crates/rheon-core/src/kalman/gate.rs:1-80` (the bound `sqrt(1 + e/(n_kish − e −
  1))`, with `n_kish` at the filter's own retention); the default `max_error_inflation = √2`
  for a linear-Gaussian `kalman` (plan entry 763, commit `090a55b35`, 2026-12-18; the prior's
  credit, plan entry 792, same day). Builder: `kalman(coef_half_life=...)` with nothing else
  set.
- **What happens:** Once the memory has filled, `n_kish = (1 + λ)/(1 − λ)` is a constant of the
  spec, and so the gate's verdict is too: serve every row or none. The bound is the sampling
  variance of a least-squares fit of a **still** truth over that memory. A discount filter is
  chosen because the truth moves, and then the forecast error has two parts: sampling
  variance, which a shorter memory raises, and lag behind the drift, which a shorter memory
  lowers. The gate reads the first part only. So the user who shortens the half-life to follow
  a fast drift crosses a cliff where everything is withheld, and the user who lengthens it to
  be served gets a fit whose error against the noise is far past the `√2` the gate is named
  for, served without a word.
- **Evidence:** `kal_gate2.py`, `kal_gate3.py` (newest build; the 2.2.0 build and the build of
  2026-12-13 for the share served). Canonical drifting-coefficient streams, 20,000 rows, noise
  sd 1, standard-normal features, every coefficient a random walk; `half_life=1000`, all else
  default. "RMSE, gate off" is the RMSE of `pred_y` over rows 500 on with
  `max_error_inflation=inf, min_weight=0`.

  | features, drift sd a row | `coef_half_life` | share served, newest build | share served, 2.2.0 | RMSE, gate off |
  |---|---|---|---|---|
  | 20, 0.05 | 10 | 0.0000 | 0.9989 | 1.680 |
  | 20, 0.05 | 14 | 0.0009 | 0.9989 | 1.621 |
  | 20, 0.05 | 20 | 0.9978 | 0.9989 | 1.616 |
  | 20, 0.3 | 3 | 0.0000 | not run | **5.605** |
  | 20, 0.3 | 5 | 0.0000 | not run | **5.607** |
  | 20, 0.3 | 14 | 0.0009 | not run | 6.171 |
  | 20, 0.3 | 20 | 0.9978 | not run | 6.673 |
  | 20, 0.3 | 30 | 0.9978 | not run | 7.532 |
  | 10, 0.5 | 3 | 0.0000 | not run | **4.931** |
  | 10, 0.5 | 7 | 0.0000 | not run | 5.324 |
  | 10, 0.5 | 10 | 0.9987 | not run | 5.692 |
  | 10, 0.5 | 30 | 0.9988 | not run | 8.047 |

  On the 20-feature stream with drift 0.3 the best half-lives (3 to 5 rows, RMSE 5.6) are
  withheld in full, and the first one served (20 rows) is 19% worse, at 6.7 times the noise
  sd; the target's own sd is 120, so the withheld forecasts explain 99.8% of its variance. In
  `kal_gate.py`, at the cliff's edge the gate does not sort rows by quality either: with 6
  features and `coef_half_life=5` it withheld 75% of rows, and the served rows' RMSE was
  1.288 against 1.284 over all rows; with 3 features and `coef_half_life=3`, 18% withheld,
  1.249 against 1.246. No warning is raised when the spec is built, although the outcome is
  known from `k_total` and `coef_half_life` alone; the docstring says so in a subordinate
  clause ("the bank says nothing before the rows").
- **How it got here:** `ewridge` gained a gate on the estimate's sampling error (the bound at
  `√2`), sound for a regression of a still truth. Plan entry 763 (2026-12-18) applied it as a
  uniform default to `rls` and the linear-Gaussian `kalman`; `gate.rs` records that the
  filter's own per-row variance was rejected because it "withheld for good the high-leverage
  rows of a settled filter", measured "on a still truth". Entry 792 then credited the prior so
  that a strong `p0` is served earlier. Each step measured the gate where the coefficients do
  not move, the one condition under which `kalman` is the wrong model to choose. The tests
  beside it (`crates/rheon-core/src/kalman/tests/gate.rs`, 483 lines, written with the code)
  hold the formula, not the outcome on a drifting stream.
- **Since:** the newest build only (the gate is not in 2.2.0 or in the build of 2026-12-13,
  which serve 99.9% under `below_min_weight` for the first rows).
- **A better answer:** For a model whose state is declared to move, do not gate on a
  still-truth bound by default. Either (a) keep the 2.2.0 behaviour for `kalman` (a warm-up of
  about `k_total` rows) and leave the bound as an opt-in, or (b) gate on what the filter
  itself measures out of sample: the realised one-step error against the noise the filter
  estimates is already tracked (`R_j` is the mean of `ν²/v`), so "served rows are worse than
  X" can be asked of the data. In either case, refuse or warn at build time when the spec's
  own constants make every row null.
- **Checked:** run (newest build, 2.2.0 build, build of 2026-12-13) and read
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-flt-02). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: with ten features and `coef_half_life=5` the newest build serves 0 of 8,000 rows (`above_max_error_inflation`) and the 2.2.0 build serves 99.9% of them at a root mean square error of 1.48; at 10, 20 and 50 both serve 99.7% or more. On `main` only, in no release.

<a id="flt-03"></a>
#### FLT-03: the eigen-direction cap that repaired the forgetting of correlated features runs a full eigendecomposition on every row while any direction sits at the prior, which for a collinear pair is for ever

- **Kind:** performance, accumulated decision
- **Severity:** Medium. With one duplicated feature among 50 a row of `kalman(coef_half_life)`
  costs 240 to 510 µs for the whole stream against 8 to 15 µs in the build of 2026-12-13 and 1.5
  to 6 µs under `q` in the newest build; the first 100 rows at 100 features cost 1.9 ms a row
  against 0.13 ms. The outputs are right (the repair holds, see the recheck of KAL-01).
- **Where:** `crates/rheon-core/src/kalman/discount.rs:866-1000` (the Gershgorin/Frobenius
  bound, and `evd::self_adjoint_evd` of the sized block when the bound cannot rule the cap
  out). Setting: `coef_half_life` (the form the builder requires unless `q` is given).
- **What happens:** The discount `P ← F P F` must not carry any direction past the prior
  variance. The repair of 2026-12-13 does this exactly, by eigenvalues, and skips the
  decomposition only when a cheap bound shows that no eigenvalue can reach the cap. A direction
  the rows have not yet observed is at the cap by definition, so the bound cannot clear it and
  the `O(k³)` branch is taken on that row. That is every row of the opening (until about `k`
  rows have spanned the space), every row after a long silence, and every row for good when the
  rows never span the space: a duplicated column, a spread beside its two legs, a full set of
  dummies beside the intercept.
- **Evidence:** `kal_time2.py`, `kal_time.py` (process CPU time on one thread, the minimum of
  three runs of each length, cost of a block of rows by difference; the builds were run one
  after the other, not alternated, so read the ratios, not the digits). `coef_half_life=200`,
  `half_life=1000`, 8,000 rows, µs a row.

  | case | rows | newest build, discount | build of 2026-12-13, discount | newest build, `q` |
  |---|---|---|---|---|
  | 50 independent features | first 100 | 517 | 81 | 95 |
  | 50 features, the last a copy of the one before | first 100 | 276 | 73 | 85 |
  | 50 features, the last a copy | 500 to 8,000 | 238 to 513 | 8 to 15 | 1.5 to 6 |
  | 50 features, the last a dummy on 1 row in 500 | 500 to 8,000 | 10 to 33 | 3.5 to 5.3 | 3.5 to 5 |
  | 100 independent features | first 100 | 1,946 | 132 | 110 |
  | 100 independent features | 2,000 to 8,000 | 56 to 66 | 11 to 17 | 7 |

  The first-100-row figures include about 45 µs a row of fixed cost of the call. The 2.2.0
  build shows the same opening cost (3.3 ms a row at 100 features in `kal_time.py`). The last
  row suggests the settled filter at 100 independent features is also three to five times
  dearer than before; that was measured once and not taken apart.
- **How it got here:** The earlier slot-by-slot cap stopped observed directions forgetting
  under correlated features (KAL-01, High). Commit `bc8bb925a` (2026-12-13) replaced it with
  the cap by eigen-direction, which is the right law, with two cheap exits for the settled
  case; `d75e3f66a` (2026-12-14) recovered the instruction budgets of the benchmarked shapes.
  The budgets measure settled filters on full-rank designs, so the shapes where the exits do
  not apply were not weighed.
- **Since:** the 2.2.0 build (first-row cost; the collinear case was timed in the newest build
  and the build of 2026-12-13 only).
- **A better answer:** A direction at the cap stays an eigenvector at the cap until a row has
  a component along it: the update `P ← P − g z'P` leaves `u` untouched when `z'u = 0`. Keep the
  capped subspace (a basis `U`, found by the one decomposition that first met it), discount
  `P − cap·UU'` by the cheap scaling, and fall back to the decomposition only on a row with
  `|z'U|` above rounding or when the bound on the remainder fails. That is `O(k²)` a row for
  the duplicated column and for the opening after its first rows.
- **Checked:** run (newest build, build of 2026-12-13; 2.2.0 build for the opening) and read
- **The lead's note:** Also filed as [SPD-05](CROSS-CUTTING.md#spd-05); counted once, here.

<a id="flt-04"></a>
#### FLT-04: under `start="known"` or `"heuristic"` (so under every seasonal or damped fit) `holt`'s predictions depend on the unit of the weights

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. Multiplying every weight by 0.01 raised the forecast RMSE of the 140
  rows after the start from 1.11 to 3.00 noise sds, and the effect lasts several seasonal
  half-lives; it needs a weight column and a fixed start, and the warm start is exact.
- **Where:** `crates/rheon-core/src/holt/ets.rs:118-165` (`fixed_gain`, and the held weight
  "saturated at the stream's own cadence, `1/(1 − λ)`", a count of unit-weight rows). Builder:
  `holt(start="known" | "heuristic", weight=...)`; `seasonal` and `damping_half_life` require
  one of the two starts.
- **What happens:** A fixed start seeds each component's held weight at `1/(1 − λ)`, the weight
  a stream of rows of weight 1 saturates at, and each gain is `w/(λ·W + w)`. With weights of
  mean `c` the seed is worth `1/c` times as many rows as intended: small weights make the start
  nearly immovable, large ones make it worth nothing. The stream forgets the seed at its own
  half-lives (the seasonal one counted per visit of a phase), so the dependence fades, slowly.
  The repository's rule is that a constant factor on the weights moves no prediction; the warm
  start keeps it (1e-13), and `kalman` keeps it by scaling its prior with the mean weight.
- **Evidence:** `holt_wscale.py`, `holt_ets.py` part 2 (newest build; the build of 2026-12-11
  gives the same numbers). 2,000 rows, period 12, noise sd 1, lognormal weights (sigma 0.5)
  times `c`; `half_life=20`, `trend_half_life=80`, `seasonal_half_life=60`,
  `start="heuristic"`, additive season. RMSE of `pred_y` by block of rows:

  | `c` | rows 60-200 | 200-500 | 500-1,000 | 1,000-2,000 | largest move of a prediction against `c = 1`, rows 60-200 |
  |---|---|---|---|---|---|
  | 0.01 | 2.996 | 1.433 | 1.021 | 1.069 | 3.54 |
  | 0.1 | 1.644 | 1.137 | 0.992 | 1.069 | 1.50 |
  | 1 | 1.107 | 1.096 | 0.991 | 1.069 | 0 |
  | 10 | 1.060 | 1.098 | 0.991 | 1.069 | 0.70 |
  | 100 | 1.061 | 1.098 | 0.991 | 1.069 | 0.79 |

  In `holt_ets.py`: `start="known"` with an additive season moved by up to 0.31 (`c = 3`),
  0.94 (`c = 0.01`) and 1.82 (`c = 100`); `start="heuristic"` with no season by 5.6, 42 and
  13; the warm start by 2e-13.
- **How it got here:** The fixed forms were added on 2026-11-24 (plan entry 488) to match
  statsmodels operation for operation at unit weights on an even clock, which they do (0.0
  difference over 2,000 rows, `holt_ets.py` part 1). The saturated seed is what makes that
  match exact, and it is written in rows. Weights were then given their meaning through the
  same gain as the warm form, without a unit for the seed.
- **Since:** every build (checked in the build of 2026-12-11 and the newest).
- **A better answer:** Seed the held weight at `w̄/(1 − λ)`, with `w̄` the mean weight of the
  rows the start has seen (the first row's weight for `known`, the buffered rows' mean for
  `heuristic`), as `kalman` scales its prior. Unit weights keep the statsmodels match to the
  bit, and a constant factor cancels.
- **Checked:** run (newest build, build of 2026-12-11)
- **The lead's note:** Also filed as [OUT-11](CROSS-CUTTING.md#out-11); counted once, here.

<a id="flt-05"></a>
#### FLT-05: `kalman`'s `se_coef` under `coef_half_life` is the error of a truth that drifts at exactly the chosen speed; when the half-life is too long it understates the coefficient error several-fold while every innovation diagnostic reads calibrated

- **Kind:** theory
- **Severity:** Medium. A diagnostic that misstates its own uncertainty under a plausible
  setting: with a half-life 4 and 16 times the matched one, `(coef − truth)/se_coef` has
  variance 12 to 17 and 90 to 210 where 1 is claimed, and nothing in the output says so.
- **Where:** `emit_se_coef` on `kalman(coef_half_life=...)`; the noise estimate `R_j`, the mean
  of `ν²/v` (`python/rheon/_spec_kalman.py`, the note "Noise calibration and weight
  equivariance"; the Rust lines were not located).
- **What happens:** By the builder's text, `R_j` "scales only `se_coef` and innovation
  diagnostics" under `coef_half_life`: `se_coef` is the root of `P_ii` in units of the
  estimated noise (read from the text, not from the code). `P` is what the discount law says, whatever
  the truth does; `R_j` is fitted so that the innovations have unit variance, so a filter that
  lags its truth reads the lag as observation noise. The innovation side is therefore
  calibrated by construction at any half-life (which is right for intervals on `y`), and the
  coefficient side inherits only a scalar inflation, far short of the lag.
- **Evidence:** `kal_default.py` (newest build). Canonical drifting stream, 20,000 rows, 3
  features in units 1, 1e3 and 1e-3, noise sd 1, coefficient steps of sd 0.02 (the matched
  discount half-life is about 34 rows), `half_life=1000`, defaults otherwise; rows 2,000 on,
  three seeds.

  | `coef_half_life` | RMSE (textbook filter with the true `q`, `R`: 1.030 to 1.039) | mean `mahal²` | coverage of ±1.96·sqrt(`forecast_var_h0`) | variance of `(coef − truth)/se_coef`, by slope |
  |---|---|---|---|---|
  | 50 | 1.036 to 1.045 | 1.001 to 1.004 | 0.949 to 0.951 | 1.4 to 1.8 |
  | 200 | 1.085 to 1.094 | 1.003 to 1.008 | 0.949 | 12 to 17 |
  | 800 | 1.270 to 1.301 | 1.010 to 1.031 | 0.943 to 0.947 | 89 to 210 |

- **A better answer:** State in the keyword's text that `se_coef` is conditional on the drift
  speed, and give the reader the check the filter can already make: the estimated `R_j`
  against a noise level known or estimated at a shorter half-life, or the out-of-sample
  log-likelihood (`emit_loglik`) across a small grid of half-lives, which does fall as the lag
  grows. Whether the how-to on choosing a drift speed says this was not checked.
- **Checked:** run (newest build)

### Earlier findings rechecked (FLT)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| KAL-01 | fixed | run (`kal01.py`, newest build and build of 2026-12-13) | With features correlated at 0.99 and 0.999 the step recovered after `h` and `3h` rows is 0.38 to 0.49 and 0.85 to 0.88, as `rls`; the older build gave 0.014 to 0.14 and 0.06 to 0.41. The cost of the repair is [FLT-03](#flt-03). |
| TS-01 | fixed | run (`kal_ref.py`, `kal_ref2.py`) | Under `q` the drift is `q·d`: on a row clock the predictions equal a textbook filter to 2.7e-15, and on a bursty clock with a gap cap the coefficients agree to 9e-4 after row 100 (the remainder is the prior's scaling by the mean weight, below). |
| RUN-10 | not rechecked | | |
| TS-03, TS-04, SSP-02 | not rechecked | | The smoother and the horizon forecasts' cost were not timed. |
| TS-05 | not rechecked | | |
| KAL-02, KAL-03, SSP-01, SSP-03 to SSP-09 | not rechecked | | |

### Checked and found sound (FLT)

- `kalman` under `q`, fixed `obs_var`, `standardize=False`, on a row clock: predictions equal a
  numpy textbook filter to 2.7e-15 over 5,000 rows; `mahal` and `loglik` equal the textbook's
  `|ν|/sqrt(S)` and Gaussian density to 2e-4 (`kal_ref.py`).
- `kalman` at the defaults with a near-matched `coef_half_life`: RMSE within 0.6% of the
  textbook filter given the true `q` and `R`, with features in units 1, 1e3 and 1e-3; 10 of
  20,000 rows withheld; mean `mahal²` 1.00; a 95% band from `forecast_var_h0` covers 0.949 to
  0.951 (`kal_default.py`).
- `holt` with `start="known"` and an additive season on an even clock at unit weights equals
  statsmodels' `ExponentialSmoothing` at the matching fixed gains exactly (largest difference
  0.0 over 2,000 rows, `holt_ets.py`).
- `holt`'s warm start is invariant to a constant factor on the weights (2e-13,
  `holt_ets.py`), and on steps within a factor of three of each other it behaves as on an even
  clock (`holt_proto.py`, the uniform row).
- The written-out Holt recursion reproduces the library's RMSE to four digits on every clock
  tried, so `holt.rs` computes what its header says (`holt_proto.py`).

### Leads not confirmed (FLT)

- With row weights, `kalman` under `q` and fixed `obs_var` differs from a textbook filter that
  takes `p0·obs_var` as the prior (coefficients by 0.02 to 0.05 in the first rows, 9e-4 after
  row 100), and `forecast_var_h0` equals `z'P⁻z` plus about `obs_var/1.54`, not `obs_var` and
  not `obs_var/w`. Both look like the documented scaling by the mean weight; the exact
  reference was not built, so this is not shown to be right or wrong (`kal_ref3.py`).
- `forecast_var` at horizons above 0, `forecast_sum`, the fixed-lag and fixed-span smoothers,
  the extended and unscented filters, `share_p`, `revert_half_life`, the square-root form,
  several targets with different null patterns, groups and saved states: not run.
- The settled cost of the discount at 100 independent features (56 to 66 µs a row against 11
  to 17 in the build of 2026-12-13) was measured once; alternate the builds and profile the
  bound to settle it.
- `holt`'s multiplicative season, the heuristic start on a clock with missing phases, and
  `ModelBank.predict` across a gap: not run. Holt-Winters against statsmodels' `ETSModel`
  with estimated parameters is not comparable (rheon fixes the gains by half-lives) and was
  not tried.
- In `holt_proto.py` a discounted least-squares line at the level's half-life forecast better
  than `holt` at its default `trend_half_life = 4 × half_life` on one family of streams (1.035
  against 1.137); one truth only, so no claim is made about the default.

<a id="area-glx"></a>
## Generalized linear models and Tobit (GLX)

### Coverage (GLX)

Read: the builders' docstrings of `glm` and `tobit` in full (`python/rheon/_spec_glm.py`, `_spec_tobit.py`); in `crates/rheon-core/src/glm/`: `restart.rs` (module docs, `forgets`, `started`, `rearms`), `cfg.rs` (head), `level.rs` (the identification rule and its changes since 2.2.0), the start test in `gap_tests.rs`; in `glm.rs`: `dispersion_of`, `dispersion_read`, the learn step's dispersion sums and restart call, `refit_give_up`. Not read: `prox.rs`, `refit.rs`, `adaptive.rs`, `curvature.rs`, `risk.rs`, `cadence.rs`, `family.rs`, and all of `tobit`'s Rust (tested black-box only). History: `git log` on the area's files, and the changelog entries on `max_step`, the restart and the refit budget.

Ran (20 scripts, all under the newest build; the restart and spike scripts also under the 2.2.0 build and the builds of 2026-12-11, -12 and -13): the default `glm` under a half-life against the decayed maximum-likelihood fit and the truth (Poisson, binomial, Gamma; 60 streams a case); eleven family, link, offset and exposure combinations against statsmodels; units, shifts, weights, constant and duplicate columns, separation; one extreme target; groups past the refit budget; cost by feature count; `tobit` against a direct scipy likelihood, with its edges; the canonical logistic, rare-event and Poisson streams on regular and session clocks.

Not covered: `se_gate="probability"`, `refit_span`, the accuracy of `solve_every`, the Tweedie beyond the earlier gate script, the inverse and power links beyond one oracle case each, brackets and `left_column`/`right_column` in `tobit`, saved states, and the per-row cost of `tobit`.

### How this area got here (GLX)

`glm` entered the core on 2026-11-21 (plan entry 500) as a recursive IRLS. Within ten days it gained exact proximal row steps for the links with a bounded domain and a guard on upward log-link steps (plan entry 581, 2026-11-24), an adaptive refit of the first rows that became the default start (plan entries 587 and 584, 2026-11-28 and 2026-12-01), a penalty in each feature's spread, and a serving gate on the linear predictor's standard error. The reviews of 2026-12-11 to -13 found the gate serving rows while the fit was still climbing and reading the dispersion low on sparse targets; one commit answered seven of those findings (`ab21231d8`). Since 2026-12-13 the files took about 36 more commits, 30 of them after the 2.2.0 release: the default `min_weight` read against Kish's size (plan entry 753), weights read over their own size (782, 788), offset and exposure (803), probit, cloglog, the negative binomial and the inverse Gaussian (804, 805), identity and sqrt links (814), a replay inside the adaptive refit (815), a restart after a history of less than one row (870), a re-read of past curvature under the log link (871), a proximal guard for the binomial (872), a second gate on the probability (864). Parts of `glm.rs` were moved out three times to stay under the source size cap and the file is 229 KB again; 119 commits touch the model in 32 days. `tobit` is three days old (first commit 2026-12-20, 26 commits).

What the sum does today, from the runs below. The core estimate is sound and well held: at the defaults, on stationary streams, every family and link tried sits within 0.06 standard errors (root mean square) of statsmodels with no decay; the one-pass fit under a half-life is within 0.02 to 0.5 sampling standard deviations of the decayed batch fit and no farther from the truth than that fit is; `se_eta` is honest to conservative (mean squared z 0.8 to 1.0); and the outputs are exactly invariant to feature scale, weight scale and, for the Gamma, target units. `tobit` matches a direct likelihood maximization to 0.05 standard deviations. The gates withhold little on ordinary streams (0.2% to 4%), and what they withhold on sparse streams is now withheld for cause.

The weak points are all where two separately added mechanisms meet on an input neither was written for. The restart (870) reads "the start has served a fit" from the level alone where no refit will run, and the Poisson's level can be identified by one row; under any decay such a target then starts again on every row and never serves ([GLX-01](#glx-01), newest build only: a repair of a failure after long gaps that broke the no-refit path on dense streams, held by a test whose counts are near 1). The step cap's default is decided by how the first rows are fitted, so the default fit has no bound on what one late row may do, and the Poisson's gate, with its dispersion fixed at 1, cannot see it ([GLX-02](#glx-02)). The Gamma has the opposite pair: a guarded step and an unguarded Pearson floor in the gate ([GLX-03](#glx-03)). And the exact penalized solve on every row costs a factorization where the model's own batched cadence is thirteen times cheaper ([GLX-04](#glx-04)).

### Findings (GLX)

<a id="glx-01"></a>
#### GLX-01: A Poisson `glm` with no refit (`refit_rows=0`, or any group past `refit_budget`) under any finite half-life starts again on every row and serves nothing once counts are 17 or more

- **Kind:** implementation, accumulated decision
- **Severity:** High. A documented setting, and the default on a panel of more than 1,280 groups, withholds every row of a stream with the reason `below_min_weight`; a regression in the newest build (the 2.2.0 release is sound).
- **Where:** `crates/rheon-core/src/glm/restart.rs:79-89` (`forgets`), `:116-126` (`started`: `Some(r) if r.done => !r.over_budget || levels`, `None => levels`); `crates/rheon-core/src/glm.rs:4562` (the call); `crates/rheon-core/src/glm/level.rs:18` and `:150-153` (the Poisson's level is identified when `1 / (m - 0.5) <= 0.25^2`, that is at a first count of 17); the builder keywords `refit_rows`, `refit_budget`, `half_life`.
- **What happens:** The restart added for histories that have decayed to less than one row fires when `lam * w_target` is below the rows' own size and below the row's weight, and the target's "start has served a fit". For a target with a refit, "served" needs a refit check to have been tried, which is the hysteresis that keeps a new stream from restarting. For a target with no refit (`refit_rows=0`) or a refit given up past the budget, "served" is the level alone. A Poisson count of 17 or more identifies the level on the first row. On the second row the history is one row decayed by one step, `lam * 1 < 1`, so the target starts again and learns that row as its first; the third row finds the same, and so on for the life of the stream. `w_target` never passes 1, so the bank reports `below_min_weight` while the `weight_sum` it writes on the same rows is in the hundreds (with `min_weight=0` the reason turns to `not_identified`). Without decay `lam * 1 < 1` is false and nothing happens; a first row of weight 3 before unit weights, or a first count under 17, breaks the loop. The Gamma, Tweedie, binomial and negative binomial need more than one row for their level and are not affected.
- **Evidence:** `g4_restart_loop.py` (one spec, no group, 2,000 rows, three features, `family="poisson"`, `refit_rows=0`, regular clock; everything else default):

  | target's mean | half-life | newest build: share served, first served row | 2.2.0 build |
  |---|---|---|---|
  | e^2, e^3 | 200 | 0.998, row 5 | 0.998, row 5 |
  | e^4 (55) | 200 | 0.983, row 34 | 0.998, row 5 |
  | e^5 (148) | 200 | 0.861, row 278 | 0.998, row 5 |
  | e^6 (403) | 200 | 0.000, never | 0.998, row 5 |
  | e^8 (2,981) | 20, 200, 2,000, 1e6 | 0.000, never (`below_min_weight` on 2,000 of 2,000 rows; `weight_sum` at the last row 29.4, 288.8, 1,442.4, 1,997.6) | 0.998, row 5 |
  | e^8 | none | 0.998, row 4 | 0.998, row 4 |
  | e^8, first row's weight 3 | 200 | 0.997, row 6, root mean square log error 0.002 | |
  | e^8, default refit | 200 | 0.998, row 5 | |

  The streams at e^4 and e^5 have their first count under 17 at rows 29 and 273 and serve from five rows later (rows 34 and 278); the streams at e^6 and above have no such count (smallest counts 45 and 400) and never serve. On a panel, `g2_budget_level.py` (1,284 groups fed in turn, 600 rows each, the same rows in every group, half-life 200, defaults): groups 0 to 1,279 are identical to the bit; a group past the budget serves 0.988, 0.992, 0.943, 0.537, 0.000, 0.000, 0.000 of its rows at means e^1, e^3, e^4, e^5, e^6, e^8, e^12, where a group inside it serves 0.988 to 0.992 throughout. `g3_giveup.py` reproduces the given-up path with one group (`refit_budget=0.1`) and shows the Tweedie, Gamma and negative binomial unaffected. The one warning the bank raises says that the group "keeps the fit made in one pass"; it does not serve it.
- **How it got here:** (1) Groups past the budget, and `refit_rows=0`, run a one-pass start from the identified level under a step cap of 1. (2) The level waits for identification with a cut of 0.25 where no refit is pending (in place by 2026-12-13). (3) Plan entry 870 (2026-12-20, after 2.2.0) added the restart for a real failure after gaps of 20 half-lives, with its hysteresis tied to the refit's first check; for targets without a refit the module docs say "the start is the level's alone", which holds no hysteresis when one row identifies the level. (4) The test that holds "the start is not started again" (`gap_tests.rs:533-557`) runs every family with and without a refit, on a stream whose linear predictor is `-0.2 + ...`: Poisson means near 1, where no first count reaches 17. The repair is right for the input it was written for and wrong beside it.
- **Since:** the newest build only. The builds of 2026-12-11, -12 (`2e11f39`), -13 and the 2.2.0 build serve all of these streams (`g3_giveup.b*.out`, `g4_restart_loop.b6.out`).
- **A better answer:** Give the restart its own hysteresis, independent of the refit: read the line only once the target's history, since its last start, has weighed at least one row after a row's decay (a latch set when `lam * w_target >= m`, cleared by a restart). A new stream sets it on its third row, and a history that later decays below one row still starts again. Add to the start test a Poisson stream with counts in the hundreds and `refit_rows=0`. Separately, a row withheld because the target's own weight is short should not stand beside a `weight_sum` of hundreds with nothing that shows the target's own weight.
- **Checked:** run (newest build, 2.2.0 build, builds of 2026-12-11, -12, -13); read (`restart.rs`, `level.rs`, `gap_tests.rs`)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-glx-01). On a single stream the bank does raise one warning, that `min_weight` has not been met on any row for the last half-life; on the panel the only warning is the budget notice at group 1,280. The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: a default Poisson panel of 1,400 groups with a mean count of about 55 and a half-life of 200 is served on 97.3% of rows in groups 0 to 1,199 under both builds; groups 1,300 to 1,399 are served on 0.0% under the newest build and 97.3% under the 2.2.0 build, with the one refit-budget warning at group 1,280 in both. On `main` only, in no release.

<a id="glx-02"></a>
#### GLX-02: After one extreme count a default Poisson `glm` overshoots the decayed maximum-likelihood fit it follows, serves a third of the next thousand rows off by more than a factor e, and reads their error at a few hundredths

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A realistic edge (one corrupted or burst count) at the defaults; the documented `max_step=1.0` removes it at no measured cost on clean streams.
- **Where:** `crates/rheon-core/src/glm/cfg.rs:5-10` (`default_glm_max_step`: no cap wherever a refit runs, which is the default); the builder keyword `max_step`.
- **What happens:** With the default adaptive refit the per-row step is uncapped for the rest of the stream. A target of 1,000 times its mean moves the intercept in one step by +1.35 where the decayed maximum-likelihood fit of the same rows moves it by +0.19: the row's step is solved against the past rows' curvature as the fit before the row left it, and under the log link that curvature would have risen with the fit. The fit then returns over more than two half-lives. Every one of those rows is served, and `se_eta` on them reads 0.02 to 0.04, since the Poisson's dispersion is fixed at 1 and nothing else in the gate sees the row.
- **Evidence:** `c3_spike_cost.py <multiple>` (12 streams of 4,000 rows, three standard-normal features, intercept 0.5, half-life 500 on a regular clock, defaults; row 2000's target set to the multiple of its own mean; rows 2001 to 3000, every fifth; reference = the decayed maximum-likelihood fit refitted at each of those rows by an own IRLS, which equals statsmodels `GLM(freq_weights=0.5**(age/half_life))` to 6e-16). Root mean square of `log(pred / true mean)`, median over streams (largest stream), then the share of rows off by more than 1:

  | target at row 2000 | default | `max_step=1.0` | decayed maximum likelihood |
  |---|---|---|---|
  | 100 x its mean | 0.124 (0.239), 0.000 | 0.124 (0.239), 0.000 | 0.116 (0.194), 0.000 |
  | 300 x | 0.373 (0.710), 0.010 | 0.294 (0.379), 0.003 | 0.307 (0.441), 0.003 |
  | 1,000 x | 1.092 (2.962), 0.347 | 0.329 (0.557), 0.010 | 0.730 (0.858), 0.158 |

  At 1,000 x the default's mean `(error / se_eta)^2` over those rows is 1,441 (median over streams; 1 is honest). `c1_spike.py` shows one stream row by row: default intercept 1.856 on the row after against the decayed fit's 0.696, worst served row off by 5.02 in log units, 406 served rows off by more than 1. What the cap costs on clean data, same script: on a stationary stream the root mean square log error of rows 1000 on is 0.0424 with and without it; after a level jump by a factor 10 the last row off the new level by more than 0.25 comes 1,098 rows after the jump by default and 1,090 with the cap (the decayed fit's own pace by its closed form: 1,011 rows).
- **How it got here:** The cap of 1 was the rule while no refit ran. The adaptive refit became the default start on 2026-11-28 to 2026-12-01 (plan entries 587 and 584), and with it the uncapped branch became the default for the whole life of the stream, although the reason to lift the cap concerns the first rows. The changelog records the choice (a review item under plan entry 584): the cap "changed no prediction on 20 calm streams" and cut the error after a target of 1,000 times its draw by about two thirds, but moves the Poisson fit farther from the batch fit of the rows given, "so it stays an option, not the default". The yardstick there is a batch fit that the outlier has itself moved; against the truth the capped fit is 3.3 times closer than the default and 2.2 times closer than that batch fit.
- **Since:** the build of 2026-12-13 and the 2.2.0 build give the same table within 0.06 (`c3_spike_cost.m*.b4.out`, `.b6.out`); older builds not run.
- **A better answer:** Decide the cap after the start separately from the cap during it: once a target's start is over, bound a row's move of its own linear predictor (the documented `max_step=1.0`), or bound the row's score at a multiple of its model standard deviation. Independently, a row whose step was cut, or whose Pearson residual is beyond any count the fit allows, should widen what the gate reads for the Poisson and binomial, for which no dispersion estimate can.
- **Checked:** run (newest build, 2.2.0 build, build of 2026-12-13)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-glx-02).

<a id="glx-03"></a>
#### GLX-03: After one extreme target a default Gamma `glm` withholds a sound fit for up to ten half-lives: the gate's dispersion takes the squared outlier, the fit takes its logarithm

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. Output withheld for most of a stream after one bad row (a unit error of 1,000), while the fit behind it is within 0.4 in log units.
- **Where:** `crates/rheon-core/src/glm.rs:2725-2785` (`dispersion_read`: the deviance bound floored by Pearson's estimate, `bound.max(floor)`), `:4598-4603` (the row's squared Pearson residual joins the sums whenever the fit at the row was precise before its target); the builder keywords `max_se`, `dispersion_confidence`.
- **What happens:** Under the log link an upward step stops at the root of the row's penalized deviance, so a target of `m` times its mean moves the fit by about `log m` times its leverage. The gate's dispersion is the larger of a deviance bound and Pearson's estimate, and Pearson's sum takes the row's `(y / mu - 1)^2`, about `m^2`, unbounded. After the row the gate reads a standard error several times the error the fit has, until the row has decayed out of the sums.
- **Evidence:** `c2_gamma_spike.py` (one stream of 8,000 rows, Gamma shape 4, three features, half-life 500, defaults; a second run with `max_se=1e9` writes the fit and `se_eta` on the rows the default withholds).

  | target at row 2000 | rows withheld after it | last one withheld | fit's root mean square log error on the withheld rows | median `se_eta` read there | mean `(error / se_eta)^2` |
  |---|---|---|---|---|---|
  | 100 x its mean | 0 | | | | |
  | 300 x | 6 | 0.2 half-lives later | 0.535 | 1.07 | 0.247 |
  | 1,000 x | 874 | 3.8 half-lives | 0.433 | 1.42 | 0.062 |
  | 10,000 x | 4,148 | 10.3 half-lives | 0.400 | 4.27 | 0.0009 |

  In `c1_spike.py` (another draw) 1,934 of the 1,999 rows after a 1,000 x target are withheld; there the one-pass fit's intercept after the row is 2.31 (truth 2.0) and the decayed maximum-likelihood fit's is 3.9, so the fit the gate hides is the better of the two.
- **How it got here:** The two parts came from different repairs: the log link's target guard on 2026-11-24 (plan entry 581), built for the first rows and for upward steps, and the Pearson floor of the gate's dispersion on 2026-12-12 (plan entry 693), built so that the bound could not read low on rows the fit predicts precisely. Each bounds a different quantity and they were not set against one another.
- **Since:** not checked on older builds.
- **A better answer:** Let the dispersion sums take a row at the influence the fit gave it: cap the row's Pearson term at the residual the guarded step corresponds to, or use a bounded-influence scale for the floor (a decayed median of unit deviances). The gate then reads the error the fit took from the row.
- **Checked:** run (newest build)

<a id="glx-04"></a>
#### GLX-04: The default `glm` pays a factorization on every row: 438 microseconds a row at 100 features, thirteen times its own batched cadence and thirty times `ewridge`

- **Kind:** performance
- **Severity:** Medium. A cost several times what the method needs, at the default, growing as the cube of the features.
- **Where:** the builder keyword `solve_every` (default: every row); the per-row solve of `G + D` in `crates/rheon-core/src/glm.rs` (not read line by line).
- **What happens:** Each learned row re-solves the penalized system. Under a decay the penalty does not age with `G`, and under `standardize=True` it moves with the features' spreads, so no rank-one update of a factor is exact; the model offers `solve_every` and `max_rows_between_solves` for that, off by default.
- **Evidence:** `p1_cost.py` and `p2_marginal.py` (Poisson, one target, one group, half-life 500, one thread, process CPU time, minimum of 5 and of 3). Whole stream, microseconds a row at 5, 20, 50 and 100 features: `glm` 1.3, 6.4, 56.7, 408.9 (exponent 2.4 from 20 to 50 and 2.85 from 50 to 100); `ewridge` 0.7, 1.0, 2.7, 10.2. At 100 features, rows 6,000 to 12,000: default 438.0; `solve_every=25` 33.0; `half_life=inf` 506.2; `refit_rows=0` 411.7; `ewridge` 14.0. The first 6,000 rows under `solve_every=25` cost 477.0 a row, as much as the default: the batched cadence does not show during the start, which at 100 features and a half-life of 500 lasts thousands of rows (the stated end of the adaptive refit, a Kish size of 16 times the effective parameters, is above the 1,443 rows that half-life can hold).
- **A better answer:** Make a leverage-triggered cadence the default once the start is over (the model already solves early when cumulative leverage reaches `k / 16`), and apply it during the start as well; its docstring puts the cost at 0.02 standard errors at 10,000 rows (not checked here). Without decay and with the penalty's scale frozen between solves, a rank-one update of the factor is exact.
- **Checked:** run (newest build)
- **The lead's note:** Counted under [SPD-01](CROSS-CUTTING.md#spd-01): the same defect, met here from another side. The second run: [confirmed](VERIFICATION.md#v-glx-04).

<a id="glx-05"></a>
#### GLX-05: `tobit` with no limit given censors at 0 without a word: on a signed target `pred` is the mean of `max(y, 0)` and `resid` is taken against the raw target

- **Kind:** accumulated decision, implementation
- **Severity:** Low. A documented default; wrong output only for a call that names no limit on a target that goes below 0, and silent when it happens.
- **Where:** `python/rheon/_spec_tobit.py:293-295` (`left = 0.0` when no limit of either kind is given); the outputs `pred_<t>`, `resid_<t>`.
- **What happens:** The default follows one R function's convention. A target below the limit is learned as a row at the limit (the latent fit is right), `pred` is the censored mean, never below 0, and `resid` is `y - pred` with the uncensored `y`. No warning or check counts the rows below the limit.
- **Evidence:** `t2_tobit_edges.py`, case 1 (6,000 rows, `y = 0.2 + x'b + e`, 44% of rows below 0, defaults, half-life 500): coefficients 0.197, 1.011, -0.443, sigma 0.984 (truth 0.2, 1, -0.5, 1); `pred` minimum 0.0000; mean `y - pred` on served rows -0.490; root mean square of `pred - E[y|x]` 0.730 against 0.061 for `latent_mean`; mean `resid` on the rows below 0 is -1.408; no warning. With `right=5.0` and no `left`, no lower limit is applied and the coefficients are 0.187, 1.001, -0.461, sigma 1.003.
- **A better answer:** Apply no limit when none is given (the model is then a normal regression and says so), or keep the default and count the rows whose target lies strictly beyond a limit in `check()` and the summary, with a readiness warning at the first.
- **Checked:** run (newest build); read (the builder)
- **The lead's note:** Also filed as [DFL-07](CROSS-CUTTING.md#dfl-07); counted once, here.

<a id="glx-06"></a>
#### GLX-06: A feature whose level is 100,000 or more times its spread moves the default fit by 0.1 to 0.4 of its standard error; shifts up to 10,000 spreads are exact to 1e-6

- **Kind:** implementation
- **Severity:** Low. A rare shape (an epoch timestamp, a price with a very small range, used raw), past the yardstick's 0.1 on some rows only.
- **Where:** `standardize=True` (the default); the features' spread sums in `crates/rheon-core/src/glm.rs` (mechanism not located).
- **What happens:** The fit is stated to be shift equivariant. The difference from the unshifted run does not grow smoothly with the shift: it is 1e-9 and 1e-7 to 1e-6 of a standard error at shifts of 1,000 and 10,000 spreads and jumps to 1e-2 to 4e-1 at 100,000. The largest late difference of the Poisson's shifted run is the same number, 0.093, as that of a run with a constant column added, which points at one discrete event (a check or a refit that falls on a different row) rather than at rounding in the solve.
- **Evidence:** `b2_shift.py` (8,000 rows, three unit-spread features all shifted by `c`, half-life 500; `|log pred - log pred of the unshifted run| / se_eta`, largest over rows 4,000 on, then root mean square): Poisson `c = 1e4`: 1.1e-6, 3.1e-7; `c = 1e5`: 0.093, 0.010; `c = 1e6`: 0.037, 0.010 (0.37 in the first 100 rows). Gamma `c = 1e5`: 0.067, 0.030 (0.43 in the first 100 rows). Binomial `c = 1e4`: 0.080 within rows 100 to 1,000; `c = 1e5`: 0.108, 0.025. In the same script a constant column added to the features leaves the binomial fit unchanged to 4e-14 but moves the Poisson's by up to 0.15 and the Gamma's by up to 0.08 of a standard error.
- **A better answer:** Keep the features' sums about a running centre (the first row's values, or the decayed mean) so that a spread is never a difference of sums at the level's square; make the treatment of a column with no spread the same in every family.
- **Checked:** run (newest build)

<a id="glx-07"></a>
#### GLX-07: `tobit` withholds its first rows as `below_warm_rows` where its documentation says no count of rows gates it

- **Kind:** implementation
- **Severity:** Low. A label and a sentence disagree; no number is wrong.
- **Where:** the `tobit` builder's notes ("No count of rows gates it"; `min_weight` defaults to 0); the reason written by the stream (`crates/rheon-polars/src/stream/reasons.rs:91`).
- **What happens:** The first rows, as many as the fit has parameters (4 at two features, 5 at three), carry the reason `below_warm_rows`; the rows after them carry `not_converged`, `not_identified` and `above_max_error_inflation` as documented.
- **Evidence:** `t2_tobit_edges.py`, case 4 (reasons in the first 100 rows: 78 served, 16 `above_max_error_inflation`, 4 `below_warm_rows`, 2 `not_converged`; first served row 22) and `t1_tobit.py` (5 at three features).
- **A better answer:** Name the algebraic condition for what it is (`not_identified`: fewer rows than parameters), or state the count in the docstring.
- **Checked:** run (newest build)

### Earlier findings rechecked (GLX)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| GATE-01 | fixed at the defaults; worse where no refit runs | run (`g10_coldstart.py`, newest build, 100 streams of 200 rows, no decay) | Default Poisson, served rows off by more than e, largest stream: 13, 2, 1, 2, 0 at means 1, 20, 500, 1e4, 1e6 (15, 4, 26, 30, 48 on 2026-12-13); worst served log error 2.64, 2.13, 1.13, 1.68, 0.33 (was up to 20.09). Gamma unchanged and unit-free (2 rows, 1.49). With `refit_rows=0` and no decay a Poisson of mean 1e6 still serves up to 98 rows off by more than e (worst 32.3; was 164 rows); under any half-life that path now serves nothing at all ([GLX-01](#glx-01)). |
| GATE-07 | fixed in part, as on 2026-12-13 | read | The docstring's two constants had been corrected; the emitted inflation's first-order reading was not rechecked. |
| GLF-03 | fixed | run (`n1_gate_cov.py 200`, newest build) | Tweedie `p = 1.1`, `phi = 4`, mean 0.1: dispersion read over truth, median 2.35 and 1.89 at rows 100 and 149, under the truth on none of the rows read (was 0.42 to 0.47, under on 95% to 100%). The price: 5.7% of the first 150 rows served (1.2% at a half-life of 30). `p = 1.5`, mean 0.01: median 1.44 and 1.36. |
| GLF-04 | fixed in part | run (same script) | Poisson mean 0.02, no decay: realised squared error over read `se^2` in the bins (0.05, 0.25], (0.25, 0.5], (0.5, 1]: 5.94 (76 rows), 2.13 (817), 0.85 (3,085); was 11.60 (589), 2.59, 0.92. Mean squared z by row bin 10.2 (1 row), 5.3 (5), 2.72, 1.90, 1.12 (was 12.2, 7.6, 5.1, 3.15, 1.38). 24% of served rows are still off by more than 1, of 13% of rows served (was 25% of 23%). |
| GLM-01, GLF-01, GLF-02, GLF-05, GLF-06 | not applicable any more | | Findings on `ftrl` and `sgd`, outside these models. |

### Checked and found sound (GLX)

- Default `glm` under half-lives of 100, 1,000 and none follows the decayed maximum-likelihood fit: gap in units of that fit's sampling standard deviation, root mean square 0.02 to 0.18 for a Poisson of mean 1.6 and 55, a binomial at 27% events and the Gamma (shape 4 and 0.5); 0.24 for a Poisson of mean 0.14 and 0.46 for a binomial at 3% events, both at a half-life of 100. Error against the truth is 0.76 to 1.01 of the decayed fit's own in every case (`a1_decay.py 60`, 240 checkpoints a case).
- `se_eta` on served rows after row 1,000: mean squared z 0.80 to 1.02, share beyond 1.96 between 0.029 and 0.055, in all 21 cases of `a1_decay.py`.
- Eleven family, link, offset and exposure combinations (exposure lognormal with sigma 2, an offset, negative binomial, inverse Gaussian, Tweedie 1.5, probit, cloglog, Poisson identity and sqrt, Gamma inverse and log) against statsmodels at row 6,000: root mean square gap 0.007 to 0.055 standard errors with no decay (largest single 0.15), 0.002 to 0.053 at a half-life of 1,000 (`o1_links.py`).
- Exact invariances at the defaults: feature scales from 1e-6 to 1e6 (6e-15 in `log pred`, 3e-15 in `se_eta`, the same rows served), every weight times 1e-6 or 1e6 and lognormal weights times 1e4 (2e-15), Gamma targets times 1e-3 and 1e3 (3e-14), feature shifts up to 1,000 spreads (5e-9) (`b1_bound.py`).
- Separable binomial data: no NaN, slopes 12 to 19, 57% to 96% of rows served at an accuracy of 0.989 to 0.998 (`b1_bound.py`).
- Canonical streams at the defaults, regular and session clocks, half-lives 500, 2,000 and none (`r1_rare.py`): `streams.logistic` served 0.998, sum of predictions over sum of events 0.998 to 1.001, excess log loss 0.0007 to 0.0021; `streams.poisson` served 1.000, calibration 1.000 to 1.003; rare events (about 1%) served 0.965 to 0.978, calibration 0.997 with no decay and 1.013 at a half-life of 2,000.
- Groups past the refit budget, where [GLX-01](#glx-01) does not apply: a Poisson of mean 20 differs from a group inside the budget by at most 0.025 in `log pred` (0.002 at row 300); the Gamma's first served row moves from 11 to 21 and the binomial's from 11 to 66; the bank warns once and `summary()` counts them (`g1_groups.py`, `g2_budget_level.py`).
- `tobit` against a direct maximization of the decayed likelihood (scipy BFGS), 12 streams of 6,000 rows, half-life 300 and none, 31% and 84% of rows at the limit, one and two limits: gap 0.001 to 0.051 of the likelihood fit's sampling standard deviation (largest single 0.095), error against the truth 0.994 to 1.001 of that fit's, `pred` within 4% of that fit's error against the true censored mean, `p_censored` within 0.003 of the truth on average, 98.5% to 99.7% of rows served; the same table to every printed digit with target and limits times 1e3 and 1e-3 and under a shift of 100 (`t1_tobit.py 12`). Lognormal weights times 1e6 move `pred` by 1e-14 (`t2_tobit_edges.py`).
- `tobit` under noise it does not assume, for scale: Student t(3) noise moves the slopes by 4% to 6% and the mean residual by -0.007; a spread rising with a feature moves that feature's slope from 1.0 to 1.36, and `p_censored` averages 0.455 where 0.417 of rows are at the limit. This is the Tobit likelihood's own inconsistency, not the implementation's (`t2_tobit_edges.py`, case 3).

### Leads not confirmed (GLX)

- First rows of a default Poisson of mean 5: mean squared z of `se_eta` is 1.61 and 1.46 in rows 20 to 40 and 40 to 80 (1.46 and 1.21 on 2026-12-13, other seeds), 1.05 after row 80, so the gate reads its error about a fifth low just after the refit commits (`n1_gate_cov.py`). Not separated from the stopping-time effect of GLF-04; a run that records the commit row would settle it.
- Rare events at a short half-life predict 6% too many events (calibration 1.062 at about seven events in the window, 1.035 to 1.083 over six streams; `r1_rare.py`). Whether the decayed batch fit's own out-of-sample predictions do the same (the convexity of the inverse link under slope noise) was not computed; a rolling refit of that fit on the same streams would settle it.
- `solve_every=25` during the start at 100 features costs as much as a solve on every row ([GLX-04](#glx-04)). Whether and when the start ends there under a half-life of 500 was not traced.
- With the first three targets set to 0 (which breaks the loop of [GLX-01](#glx-01)), a no-refit Poisson of mean 2,981 serves from row 5 with a root mean square log error of 0.704 over 2,000 rows (`g4_restart_loop.py`): the one-pass start from a level identified on mixed rows appears to stay far off under the cap of 1. One stream only; not pursued.
- `se_gate="probability"`, the restart after a real gap, the curvature re-read under a drifting slope, and saved-state continuation were not run.

<a id="area-cls"></a>
## Classification (CLS)

### Coverage (CLS)

What was read: the builders and docstrings of `multinomial`, `ordinal` and `ew_class` (`python/rheon/_spec_multinomial.py`, `_spec_ordinal.py`, `_spec_class.py`, in full), `crates/rheon-core/src/multinomial/gate.rs` in full, and the history of every file in the area. The other Rust sources (`multinomial.rs`, `multinomial/fit.rs`, `start.rs`, `ordinal.rs`, `ordinal/fit.rs`, `ewclass.rs`, `ewclass/naive_bayes.rs`) were grepped for the lines cited, not read through. What was run, under the newest build (the `ew_class` runs `e2.py` and `e6.py` also under the 2.2.0 build, `c1.py` and `c2.py` also under the build of 2026-12-13; `multinomial` and `ordinal` exist only in the newest): `multinomial` against scikit-learn's `LogisticRegression` and a Newton fit of the decayed likelihood written for the purpose; `ordinal` against statsmodels' `OrderedModel`; `ew_class` in its three Gaussian shapes against scikit-learn's discriminant analysis and Gaussian naive Bayes and against the probabilities the stream was drawn from; the four discrete naive Bayes likelihoods against scikit-learn with decayed sample weights; units, weight scale, rare classes, a class that arrives late or leaves, separable classes, a constant and a duplicated feature, and cost by classes and features. Not covered: `calibration.rs` and `class_metrics.rs` (not read, not run); hard windows, `priors`, `reg_param`, `var_smoothing` and offsets; groups; saved states; clocks with gaps.

### How this area got here (CLS)

`ew_class` dates from 2026-09-05 (89 commits on its core file): per-class decayed moments scored as a quadratic, linear or diagonal Gaussian discriminant. Its two regularisers arrived separately: the fading ridge `precision_prior`, a required scalar in squared feature units, from the start; covariance shrinkage later, whose target was moved from `mu * I` to the diagonal after the review of 2026-12-11 showed that one feature in other units wrecked it (the changelog cites that finding; the move is pinned for older states in `crates/rheon-polars/src/spec/pinned.rs`). The ridge kept its raw unit. Its serving gate is the shared `min_weight`, whose default here is the number of features plus one, counted over all labelled rows whatever their class. The four discrete naive Bayes likelihoods were added on 2026-12-19 (plan entry 808). `multinomial` (plan entry 807) and `ordinal` (plan entry 809) were added on 2026-12-20 and repaired over the next two days (a decaying prior, an exact step scale, a restart rule, a second-order bias correction, a faster factorisation: plan entries 860 to 866); neither is in a release. Both took `glm`'s serving gate and its default `max_se = 1`.

The sum today has two opposite faces. The two new models estimate well: on every stream tried their fit follows the batch maximum likelihood fit of the same rows to a few hundredths of a standard error, is exact under a rescaling of features or weights, and stays finite on separable classes. But the gate they inherited is a rule about one log-odds index, applied to every pair of classes with one verdict a row, so the rarest class decides whether anything is served ([CLS-01](#cls-01)): with a rare class under a half-life most rows are withheld, and the withheld rows are as good as the served ones. `ew_class` errs the other way: its gate is the regression family's count of coefficients, so a quadratic discriminant with twelve features serves from row 13 of the stream, when no class has a covariance, at a log loss tens of times that of the running class shares ([CLS-02](#cls-02)); and its one ridge in raw units, the part of the 2026-12-11 unit problem that was not repaired, still wipes out any feature measured in small units for thousands of rows ([CLS-03](#cls-03)). The discrete likelihoods agree with scikit-learn to rounding.

### Findings (CLS)

<a id="cls-01"></a>
#### CLS-01: `multinomial` and `ordinal` withhold every probability of a row whenever the rarest class is not placed, so a rare class under a half-life nulls most of a stream and a class that leaves a decaying stream nulls it for good

- **Kind:** theory, accumulated decision
- **Severity:** High. An ordinary configuration (three or four classes, one rare, a half-life of 50 to 500 rows) has 26% to 99.7% of its rows withheld, and the withheld rows are measurably as accurate as the served ones; a class that stops arriving under a half-life leaves the model serving nothing for the rest of the stream.
- **Where:** `crates/rheon-core/src/multinomial/gate.rs:46-190` (every pair of classes is tested, the first failing pair returns `false` for the row), the class-share test described in `python/rheon/_spec_multinomial.py:76-88,184-190`, and the same pair of tests in `ordinal` (`python/rheon/_spec_ordinal.py:86-93`); builder keyword `max_se` (default `1`).
- **What happens:** the gate was taken from `glm`, where there is one index and one event. Here it asks that *every* class contrast `z_a - z_b` at the row, and every class's share, have a standard error of at most `max_se` on the **log-odds** scale, and it returns one verdict for the whole row. A rare class always has an imprecise log-odds (an effective count `m` gives a share standard error near `1/sqrt(m - 1/2)`, so `m` below about 1.5 fails by itself), yet its imprecision barely touches the probabilities that are served: a class with probability 0.002 known only within a factor `e` moves the other classes' probabilities by under 0.005. The rule therefore withholds `p` for the well-placed common classes because of a class that carries almost no probability. Under a half-life `h` the learned weight is about `1.44 h` rows, so a class of share `s` holds `1.44 h s` rows: at `h = 100` any class under about 1% fails the share test at most rows. When a class stops arriving its decayed count falls through that line and never returns: every later row is `not_identified`, with `max_se=float("inf")` as well (the documentation says a class with no row is never placed).
- **Evidence:** `m5.py` (multinomial), `o2.py` (ordinal), `m6.py` (a class that disappears), newest build. Streams: 20,000 rows, standard normal features, the stated softmax or cumulative-logit truth, unit weights; `half_life` and the rare class's intercept or threshold are set, everything else is the default. "Excess" is the mean log loss less the log loss of the true probabilities over the same rows; the rows the default withholds are scored from a second run with `max_se=float("inf")`. The first 500 rows are left out of every figure.

  `multinomial`, 3 classes, 4 features:

  | half-life | rare class's share | served at the default | served at `max_se=inf` | excess log loss, rows the default withholds | excess, rows the default serves |
  |---|---|---|---|---|---|
  | none | 0.0014 | 0.733 | 0.960 | +0.0022 (4,429 rows) | +0.0003 |
  | 2000 | 0.0014 | 0.602 | 0.960 | +0.0018 (6,977) | +0.0009 |
  | 500 | 0.0165 | 0.980 | 1.000 | +0.0084 (386) | +0.0035 |
  | 500 | 0.0014 | 0.141 | 0.923 | +0.0029 (15,249) | +0.0021 |
  | 100 | 0.189 | 0.996 | 1.000 | +0.0188 (75) | +0.0170 |
  | 100 | 0.042 | 0.739 | 1.000 | +0.0176 (5,089) | +0.0153 |
  | 100 | 0.0165 | 0.337 | 0.988 | +0.0159 (12,713) | +0.0153 |
  | 100 | 0.0014 | 0.003 | 0.290 | +0.0127 (5,607) | +0.0177 |
  | 50 | 0.042 | 0.355 | 0.999 | +0.0332 (12,567) | +0.0288 |
  | 50 | 0.0165 | 0.089 | 0.906 | +0.0286 (15,928) | +0.0249 |

  `ordinal`, 4 classes, 3 features, the top class rare:

  | half-life | top class's share | served at the default | served at `max_se=inf` | excess, rows the default withholds | excess, rows the default serves |
  |---|---|---|---|---|---|
  | 500 | 0.0006 | 0.187 | 0.594 | +0.0023 (7,942) | +0.0027 |
  | 100 | 0.0046 | 0.371 | 0.677 | +0.0084 (5,961) | +0.0115 |
  | 50 | 0.0319 | 0.947 | 0.995 | +0.0313 (953) | +0.0196 |
  | 50 | 0.0046 | 0.118 | 0.410 | +0.0209 (5,698) | +0.0177 |

  In every row with more than a few hundred withheld rows the withheld predictions cost the same excess log loss as the served ones (the half-life's own estimation error, not the rare class). A class that arrives for 5,000 rows and then stops:

  | model | half-life | served in rows 5,000-6,000 | 6,000-10,000 | 10,000-20,000 |
  |---|---|---|---|---|
  | `multinomial` | none | 1.000 | 1.000 | 1.000 |
  | `multinomial` | 500 | 1.000 | 0.678 | 0.000 |
  | `multinomial` | 100 | 0.486 | 0.000 | 0.000 |
  | `ordinal` (top class) | 500 | 1.000 | 0.673 | 0.000 |
  | `ordinal` (middle class) | 500 | 1.000 | 0.753 | 0.000 |
  | `ordinal` (top class) | 100 | 0.506 | 0.000 | 0.000 |

  The mirror case, a class that first arrives at row 5,000 with no half-life (`m2.py`, case C): nothing is served before row 5,051, although the two classes present were fitted from the start. The reason reported is `not_identified` throughout, which does not tell the reader that one class, and which, is holding the row.
  Well-separated classes show the same rule from another side (`e3.py`: Gaussian classes with one covariance, shares 0.5, 0.3, 0.2, no half-life, 20 streams of 3,000 rows, default `multinomial` beside default-shaped `ew_class`). The rows the gate holds are the confident ones, as the docstring says ("withholding first the rows far from the mean row ... even where their probabilities are near 0 or 1"), so with 12 features `multinomial` serves 20% of rows 200 to 1,000 and 46% of rows 1,000 to 3,000, at a mean log loss of 0.258 and 0.139 on what it serves, while the linear discriminant serves every row at 0.045 and 0.041 (the truth: 0.042 and 0.040). With 6 features it serves 64% and 82%.
- **How it got here:** both models were added on 2026-12-20 (plan entries 807 and 809) and took `glm`'s serving gate and its default `max_se = 1` as they stood ("as `glm`'s" in both docstrings). In `glm` the rule guards one log-odds index; carried to `C` classes it became "all `C(C-1)/2` contrasts and all `C` shares", still on the log-odds scale and still one verdict a row. The half-life table in the `multinomial` docstring (1% served at `h = 5` to 99% at `h = 100`) was measured with balanced classes, and the newest build reproduces it there (0.996 at `h = 100`, 0.908 at `h = 50` with a 19% class); nothing was measured with a rare class. The repository's rule against row counts as an answer to early-data problems steered the start and the gate to standard-error tests, which is sound, but the scale chosen for the test is not the scale of what is served.
- **Since:** the newest build only; neither model exists in the 2.2.0 build or earlier.
- **A better answer:** gate on the uncertainty of what the row emits. The expected excess log loss from estimation error at the row is, to second order, `tr(V_z (diag p - p p')) / 2` with `V_z` the covariance of the row's scores: a class of probability `p_c` enters with weight `p_c`, so a rare class cannot withhold the common ones, and one threshold on that scalar (the binary case reduces to `p(1-p) s^2 / 2`) keeps the meaning `max_se` has in `glm` near `p = 1/2`. Failing that, serve the probabilities and null only the fields of the class that is not placed, or renormalise over the placed classes with a flag. A class whose decayed weight has gone should fall back to its prior share (the docstring's `R/C` of a row) rather than hold every later row; and the withholding reason should name the class.
- **Checked:** run (newest build)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-cls-01). The withheld rows are not quite as accurate as the served ones: their excess log loss is 1.0 to 1.8 times that of the served rows, small against the loss of withholding them. On `main` only, in no release.

<a id="cls-02"></a>
#### CLS-02: `ew_class` serves from row `k + 1` of the whole stream, before any class has a usable covariance, and gives a declared class probability exactly 0 until its first row

- **Kind:** theory, accumulated decision
- **Severity:** High. At the default gate the first tens to hundreds of rows carry probabilities far worse than the running class shares (mean log loss 4 to 66 against 1.06 in the first 50 rows; 3.8 against 1.03 in rows 50 to 200 with 12 features), with a quarter of the early rows giving the realised class under one in a million, and the first row of every late class is scored at probability 0.
- **Where:** `crates/rheon-core/src/ewclass.rs:145-146` (`min_weight`, one floor on all labelled rows; the default floor observed in the runs is `k + 1` rows); `python/rheon/_spec_class.py:181-182` ("0.0 for any class not yet seen"), `:189-191`; every `covariance_type`, worst for `"full"`.
- **What happens:** the default floor is the regression family's: the number of coefficients a linear fit of `k` features needs. A quadratic discriminant has `C (k + k(k+1)/2)` moments to place and needs more than `k` rows **in each class** before that class's covariance has full rank; until then the class's Gaussian is the fading ridge on a rank-deficient matrix, its log-determinant is very negative, and the plug-in density is confident to tens of nats. The floor counts all labelled rows together, so it passes at row `k + 1` when a class may hold two rows. Nothing replaces the plug-in density by a predictive one (a Student-t with the class's own degrees of freedom) that would widen with few rows. Separately, a class that is declared but has not yet been seen is given probability exactly 0 rather than a prior share, so the row on which it first appears has infinite log loss.
- **Evidence:** `e3.py` (newest build; `e2.py` gives the same picture with a covariance per class). Gaussian classes with one covariance, shares 0.5, 0.3, 0.2, class means 0.8 apart in each coordinate, 20 streams of 3,000 rows, `half_life=inf`, `precision_prior=0.1` (the value of the builder's own example; the keyword is required), all else default. Mean log loss over rows where the realised class had a positive probability:

  | features | rows | `"full"` | `"tied"` | `"diag"` | running class shares | truth | rows with `p(realised) < 1e-6`, `"full"` |
  |---|---|---|---|---|---|---|---|
  | 3 | 0-50 | 4.48 | 1.31 | 3.31 | 1.06 | 0.55 | 68 of 920 |
  | 3 | 50-200 | 0.68 | 0.59 | 0.76 | 1.03 | 0.56 | 4 of 3,000 |
  | 6 | 0-50 | 18.5 | 1.32 | 5.66 | 1.06 | 0.24 | 155 of 860 |
  | 6 | 50-200 | 0.45 | 0.26 | 0.61 | 1.04 | 0.23 | 10 of 3,000 |
  | 12 | 0-50 | 66.3 | 1.02 | 6.11 | 1.06 | 0.04 | 200 of 740 |
  | 12 | 50-200 | 3.80 | 0.06 | 0.63 | 1.03 | 0.04 | 84 of 3,000 |
  | 12 | 200-1000 | 0.059 | 0.045 | 0.47 | 1.03 | 0.042 | 0 of 16,000 |

  The first served row comes after `k + 1` labelled rows in every case (0-based rows 4, 7 and 13). In addition 5 to 20 of the rows served in the first 50 (and 3 in rows 50 to 200 at 12 features) gave the realised class probability exactly 0: the first row of a class not seen before. "Running class shares" is the out-of-sample Laplace estimate `(count + 1) / (rows + 3)`, which needs no features. The quadratic and diagonal shapes are worse than it throughout the first 50 rows, and the quadratic shape with 12 features through row 200. Relative to the yardstick this is a categorical failure (a served probability of under 1e-6 for the class that occurs) at the default gate.
- **How it got here:** the model was written on 2026-09-05 with the shared `min_weight` gate; the default floor of `k + 1` is the one the regressions use and was never restated for a model that fits a covariance per class. The repository's later rule that a row count is not an answer to early-data problems left the floor as it was, and no standard-error or rank test took its place here, while the two classifiers added on 2026-12-20 received a strict gate ([CLS-01](#cls-01)). The same area therefore holds the loosest and the strictest serving rules in the library.
- **Since:** the 2.2.0 build at least (`e2.py` gives identical output under it and the newest build); older builds not run.
- **A better answer:** score each class by its posterior predictive density (multivariate Student-t with the class's Kish size as degrees of freedom), which is the plug-in Gaussian's small-sample form and widens by itself; serve a class's Gaussian term only once its own Kish size exceeds its rank requirement (`k + 1` for `"full"`, 2 for `"diag"`, the pooled size for `"tied"`), falling back to the pooled or diagonal shape before; and give an unseen declared class a prior share (the `R/C` of a row that `multinomial` uses) with a wide density instead of 0.
- **Checked:** run (newest build and 2.2.0 build)
- **The lead's note:** The second run: [confirmed, smaller](VERIFICATION.md#v-cls-02). The second run's figures are smaller than the entry's (25.6 against 66.3 for 12 features in rows 0 to 50, 1.60 against 3.80 in rows 50 to 200), with the same ranking of the shapes. The finding is mainly about the `"full"` and `"diag"` shapes, and about many short groups; on one long stream it would be Medium. In the released 2.2.0.

<a id="cls-03"></a>
#### CLS-03: `ew_class`'s required ridge `precision_prior` is one number in raw squared feature units, so features in mixed units are misfit for thousands of rows and no value suits them all

- **Kind:** implementation, accumulated decision
- **Severity:** Medium to High. With the builder's example value and features whose spreads differ by the factors met in practice (1e-4 to 1e3), the mean log loss over rows 1,000 to 20,000 is 0.33 to 0.37 against 0.07 to 0.10 for the same stream at unit scale; a required keyword, so there is no default to fall back on.
- **Where:** `crates/rheon-core/src/ewclass.rs:1258,1270,1714,2897,2910,3050` (`cfg.precision_prior * scale`, added to the diagonal of every class covariance); `python/rheon/_spec_class.py` (`precision_prior`: "in squared feature units").
- **What happens:** the ridge added to each class covariance is `precision_prior * s_c` times the identity, with `s_c = 1 / n_c` without decay and decaying geometrically under a half-life. For a feature whose variance is far below `precision_prior / n_c` the ridge is the variance, and the feature's evidence is discarded; a feature of large variance is untouched. With `precision_prior = 0.1` and a feature of standard deviation 1e-3 the ridge exceeds the variance until the class has 100,000 rows. The value that is right for one feature is wrong for another: small enough for the small-unit feature (1e-9 here) is no protection at all for the first rows of a class in the large-unit one.
- **Evidence:** `e6.py`, newest build and 2.2.0 build (identical output). The streams of [CLS-02](#cls-02) with 6 features, 20,000 rows, 5 seeds; "mixed units" multiplies the features by `[1, 1e-3, 1e3, 1, 1e-4, 1]`, which leaves the true probabilities unchanged. Mean log loss, rows 1,000 to 20,000:

  | shape | half-life | `precision_prior` | truth | unit scale | mixed units | largest change in a probability |
  |---|---|---|---|---|---|---|
  | `"tied"` | none | 1 | 0.101 | 0.101 | 0.385 | 0.983 |
  | `"tied"` | none | 0.1 | 0.101 | 0.101 | 0.370 | 0.983 |
  | `"tied"` | none | 1e-3 | 0.101 | 0.101 | 0.178 | 0.979 |
  | `"tied"` | none | 1e-6 | 0.101 | 0.101 | 0.101 | 0.074 |
  | `"tied"` | 500 | 0.1 | 0.101 | 0.102 | 0.151 | 0.977 |
  | `"full"` | none | 0.1 | 0.068 | 0.068 | 0.332 | 0.999 |
  | `"full"` | none | 1e-6 | 0.068 | 0.068 | 0.069 | 0.588 |
  | `"full"` | 500 | 0.1 | 0.068 | 0.069 | 0.124 | 0.997 |
  | `"diag"` | none | 0.1 | 0.101 | 0.408 | 0.556 | 0.851 |

  Rows 200 to 1,000 are worse (0.39 against 0.11 for `"tied"` at 0.1). Under a half-life the ridge does fade (`e5.py`, one stream: at a half-life of 100 the two runs agree from row 3,000; at 500 the mean excess is gone after row 10,000, though single rows still differ by up to 0.8 in probability), so the damage there is a long warm-up rather than permanent.
- **How it got here:** the review of 2026-12-11 found that shrinkage toward `mu * I` made `ew_class` depend on units, and the shrinkage target was moved to the diagonal (the changelog cites it; rechecked below and holding). The ridge is the same construction, an isotropic matrix added to a covariance in raw units, and was left: it is documented as being in squared feature units, and it is required, so each user chooses it. The documentation's example value, 0.1, and the phrase that it "washes out as weight grows" suggest it is harmless at any reasonable setting; that is true only for features of unit spread.
- **Since:** the 2.2.0 build (same numbers); older builds not run.
- **A better answer:** scale the ridge by each feature's own pooled variance (`precision_prior * s_c * diag(total variance)`), as the diagonal shrinkage target and scikit-learn's `var_smoothing` already do, so the keyword becomes a number of pseudo-rows and is unit-free; a default of about one pseudo-row then becomes possible and the keyword need not be required.
- **Checked:** run (newest build and 2.2.0 build)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-cls-03).

<a id="cls-04"></a>
#### CLS-04: the docstrings of `multinomial` and `ordinal` state that under a half-life the fit "is the decayed likelihood's own maximum"; it is a one-step approximation whose gap grows as the half-life shortens

- **Kind:** implementation (documentation)
- **Severity:** Low. The gap reaches 0.1 to 0.2 of a standard error (root mean square) at a half-life of 50 rows, but the library's fit is no worse than the exact maximum against the truth, so no served number is harmed.
- **Where:** `python/rheon/_spec_multinomial.py:63-65`, `python/rheon/_spec_ordinal.py:73-75`.
- **What happens:** one Newton step a row on an information matrix accumulated at earlier coefficients, plus the second-order bias shift, does not land on the maximiser of the decayed likelihood; without decay the gap closes as rows come, under decay it settles at a fixed share of a standard error.
- **Evidence:** `m3.py` and `m4.py`, newest build, 3 classes, 4 features, 12,000 rows; the reference is a Newton fit to convergence of the decayed weighted likelihood on the same rows, the contrasts `z_b - z_a` and `z_c - z_a` read at the next row. Gap over the contrast's standard error (information-based, and sandwich):

  | half-life | rms gap / SE | largest | rms gap / sandwich SE |
  |---|---|---|---|
  | none | 0.011 | 0.032 | 0.011 |
  | 2000 | 0.011 | 0.033 | 0.014 |
  | 500 | 0.018 | 0.050 | 0.026 |
  | 100 | 0.061 | 0.232 | 0.093 |
  | 50 | 0.125 | 0.620 | 0.191 |

  Against the truth (`m4.py`): root mean square contrast error 0.575 for the library and 0.616 for the exact maximum at a half-life of 50, 0.438 and 0.451 at 100; log loss 0.8216 and 0.8194, 0.7878 and 0.7865.
- **A better answer:** say "follows the decayed likelihood's maximum to about a tenth of a standard error at a half-life of 100 rows, closer at longer ones", with the table.
- **Checked:** run (newest build)

### Earlier findings rechecked (CLS)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| COV-01 | fixed for `ew_class`'s shrinkage; the ridge beside it stands ([CLS-03](#cls-03)) | run, build of 2026-12-13 and newest (`c1.py`) | With `shrinkage` set to `"ledoit_wolf"`, `"oas"` or 0.2 and the default target, rescaling features by 1e-4 to 1e3 moves no probability by more than 3e-6 in either build. Only the `ew_class` half of the finding was rechecked; `ew_cov` belongs to another area. |
| COV-02 to COV-05 | not applicable to this area | not checked | They concern `ew_cov` and the correlation helpers. |

### Checked and found sound (CLS)

- `multinomial` at the defaults (`half_life=inf`) follows scikit-learn's unpenalised `LogisticRegression` on the same rows: probabilities within 0.0005 from row 5,000, final coefficients within 0.0003 (standard errors about 0.02), excess log loss over the truth 0.0014 on 20,000 rows, 99.7% of rows served, first at row 35 (`m1.py`).
- `multinomial` and `ordinal` are exact under a rescaling and shift of the features (means of 100 and 5e4, scales 1e-3 to 1e3: largest change in a probability 3e-12 and 2e-12, the same rows served) and under multiplying every weight by 1e-3 or 1e3 (2e-15, 1e-15) (`m2.py`, `m6.py`, `o1.py`).
- `multinomial` with lognormal weights agrees with scikit-learn fitted with the same `sample_weight` (0.0003 in probability at row 4,999) (`m6.py`).
- `multinomial` on separable classes stays finite and serves 99% of rows; a constant feature and a duplicated feature are tolerated (98.3% served; no probability more than 0.05 from the fit without them over 5,000 rows) (`m6.py`).
- `multinomial`'s calibration with a rare class without decay: mean predicted share 0.0173 and 0.0027 against observed 0.0183 and 0.0026 (`m2.py`).
- `ordinal` with the logit and probit links follows statsmodels' `OrderedModel`: final slopes and thresholds within 0.001 (standard errors 0.01 to 0.017), excess log loss 0.0011 to 0.0014; the complementary log-log link recovers the planted slopes and thresholds to 0.015 (no reference run) (`o1.py`).
- `ordinal`'s calibration of a rare top class without decay: mean predicted 0.0312 and 0.0048 against observed 0.0320 and 0.0046 (`o1.py`).
- `ew_class` in its three Gaussian shapes agrees with scikit-learn's `QuadraticDiscriminantAnalysis`, `LinearDiscriminantAnalysis(solver="lsqr")` and `GaussianNB` on the same rows to 1.5e-4 at row 200 and 4e-6 at row 19,999, the difference being the fading ridge (`e1.py`).
- The four discrete naive Bayes likelihoods (multinomial, Bernoulli, complement, categorical) equal scikit-learn's estimators fitted with sample weights decayed to the predicted row, to 2e-15, at a half-life of 300 (`e5.py`; with the decay taken to the last learned row instead the difference is 2e-5 to 2e-4, which is the documented convention, not an error).
- Cost a row on one thread (`m6.py`, `o2.py`, 4,000 rows, minimum of 3): `multinomial` 6.5 µs at 3 classes and 4 features, 36 µs at 3 and 16, 218 µs at 3 and 48, 714 µs at 12 and 16 (a factorisation of the `(C-1)(k+1)` square a row); `ordinal` 3.5 µs at 3 classes and 4 features, 67 µs at 3 and 48, 183 µs at 12 and 48; `ew_class` 1 to 3 µs at 6 features. A spec whose information exceeds `max_state_bytes` (12 classes, 48 features) is refused with a message that names the size needed.

### Leads not confirmed (CLS)

- Shrinkage on `ew_class` (`"ledoit_wolf"`, `"oas"`) raised the excess log loss on one nearly separable stream by 0.06 to 0.2 nats through row 5,000 (`c2.py`); scikit-learn's `LinearDiscriminantAnalysis(shrinkage="auto")` loses as much or more on the same rows, so this reads as a property of that stream (the signal lies along a small eigenvalue), not of the estimator. An ordinary stream and a comparison of the intensity itself with scikit-learn's would settle it.
- Whether the share test or the contrast test binds in each cell of [CLS-01](#cls-01)'s tables was not separated; reading the share test's code path and logging both would settle it.
- `multinomial`'s cost was not compared with a rank-`C-1` update of the factor; with the prior re-read each row a full factorisation may be forced. The exponent in the frame size measured here is 1.4 to 1.7, below cubic, at up to 98 coefficients.
- `ordinal`'s complementary log-log link was checked only against the planted truth, and no model in the area was run with groups, a clock with gaps, sessions, an embargo, a hard window, or a saved state.
- `calibration.rs` and `class_metrics.rs` were not examined; the finding elsewhere ([API-01](CROSS-CUTTING.md#api-01)) that `pr_auc` reads high by 0.003 to 0.005 was not rechecked here.

<a id="area-gra"></a>
## Gradient, kernel and neighbour models (GRA)

### Coverage (GRA)

Read: `crates/rheon-core/src/sgd.rs` (the module text, the loss derivatives, the per-row rate and
unit code around lines 1930-2000, 2435-2540 and 4400-4530; not the refit, the SIMD lanes or the
state loaders), `fm.rs` (module text and settings), `knn/window.rs` (head), the builders'
docstrings in `python/rheon/_spec_gradient.py`, `_spec_fm.py`, `_spec_knn.py`, `_spec_krls.py`,
`_spec_bandit.py`, the pinned defaults in `crates/rheon-polars/src/spec/pinned.rs:1785-1845`, and
the git history of these files since 2026-12-13. `ftrl.rs`, `pa.rs`, `bandit.rs` and `krls.rs` were
tested from outside and through their docstrings, not read line by line.

Ran, all under the newest build unless a build is named: `sgd_units.py`, `sgd_memory.py`,
`sgd_memory_fix.py`, `ftrl_pa.py`, `fm_check.py`, `knn_exact.py`, `knn_check.py`,
`krls_persist.py` (also the build of 2026-12-13), `bandit_common.py`, and the earlier findings' own
scripts, unchanged, under `old/` (`krls_freeze.py`, `krls_serial.py`, `krls_poly_shift.py`,
`cen02_krls.py`, `cen01_bandit_ridge.py`, `tree02_logged.py`, `bandit_equiv.py`, `bandit_snr.py`,
`bandit_regret.py`), with their outputs under the build of 2026-12-13 beside them. Part (a) of
`knn_check.py` compares against an unscaled reference and is superseded by `knn_exact.py`; the
rerun of `old/bandit_snr.py` was cut after its first policy, and `bandit_common.py` covers the rest.

Not covered: `knn_classifier`, the RBF aggregation of `knn_regressor`, `fm` with `fields` and with
the logistic loss, `sgd`'s `invariant`, `average`, `l1`, `optimal` schedule and constraints, saved
states of these models, timings other than `knn`'s, the 2.2.0 build and the builds before
2026-12-13 (nothing here was run under them), and the bandit's fixed-`alpha` grid under the
newest build.

### How this area got here (GRA)

The gradient models began as ports of the reference packages' algorithms with those packages'
constants: `sgd` with a constant rate of 0.01, `pa` with `mode="pa1"` and `c = 1`, `ftrl` with
`alpha = 0.1` and `beta = 1`, and since 2026-12-19 `fm` (plan entry 813) with rate 0.01, ten
factors and initial latents of 0.1. Each of those constants is a number in somebody's units. The
history since is a sequence of unit repairs made one constant at a time, each after a measured
failure: features are standardised by default; the Huber cut and the tube of
`epsilon_insensitive` were restated in the target's spread (plan entries 202, 207, 271); the
gradient clip and AdaGrad's epsilon followed (plan entry 278); the row weight was restated in the
stream's own mean weight (plan entry 788, 2026-12-18); `ftrl`'s squared loss was put on a
standardised target (2026-12-13); and on 2026-12-13 commit `7de810e7d` replaced `sgd`'s constant
0.01 under a finite half-life by a step matched to the decay (`inv_scaling`, rate 1, power 1,
tending to `1 - lam`).

What was never restated is the step itself where the loss is not the squared loss. The
decay-matched step is the exact recursive-least-squares gain only when the loss has curvature 1
in the standardised coordinates. It was keyed on "no `schedule` and no `learning_rate` given",
not on the loss, so five other losses inherited it; and the sign-valued losses, AdaGrad's rate and
`pa`'s cap kept an absolute unit that the docstrings now state instead of removing. The
equivariance tests then scale those parameters with the target, so they pass at every scale and
never run a default away from unit scale. The sum today: `sgd()` for the squared and Huber losses
is right and unit-free (0.0569 noise standard deviations against the exact fit's 0.0568, at every
target unit tried); every other loss has a memory that is not the half-life (from a hundredth of
it to ninety times it), and three of the default configurations are categorical failures off unit
scale ([GRA-01](#gra-01) to [GRA-03](#gra-03)). `fm` arrived after all of the repairs and has none of them ([GRA-05](#gra-05)).

The kernel model went the other way: three rounds of repairs to its automatic bandwidth
(2026-12-11 raw units; 2026-12-13 a scale frozen from fourth moments; since then a scale frozen
from block quantiles once a serial-dependence-aware error bound is met). The last round fixed the
two defects it was written for (one outlier or a rare-event feature no longer silences the model;
a persistent feature no longer freezes a wrong scale) and in exchange withholds every prediction,
and learns nothing, until the bound is met: thousands of rows on a feature with an
autocorrelation of 0.99, and the whole of a 40,000-row stream at 0.999 ([GRA-04](#gra-04)). `knn`
(plan entry 810, 2026-12-19) was written with a scale-free default and an exact oracle and is
sound in what was tested. The bandit's units were repaired on 2026-12-13 and those repairs hold.

### Findings (GRA)

<a id="gra-01"></a>
#### GRA-01: `sgd`'s decay-matched default step is the half-life only under the squared loss; under the logistic, Poisson and quantile losses the fit's memory is the half-life divided by the loss's curvature, from 90 half-lives (rare events, never converged) to a few rows (large counts, 26 times the error variance)

- **Kind:** theory, accumulated decision
- **Severity:** High. `sgd(loss="logistic", half_life=...)` and `sgd(loss="poisson", half_life=...)`
  are ordinary configurations. On a 1.2%-event stream the fitted intercept after 30 half-lives is
  -3.03 against a true -4.50 (events predicted 4.3 times too often) and does not respond to a
  change at all; on counts with mean 25 the error variance of the linear predictor is 26 times
  that of the library's own likelihood fit. Every row is served.
- **Where:** `crates/rheon-polars/src/spec/pinned.rs:1790-1845` (`sgd_decay_default`: keyed on
  `schedule` and `learning_rate` being absent and the decay finite, whatever the `loss`);
  `crates/rheon-core/src/sgd.rs:4504-4513` (the rate `lr / (1 + lam·W/u)^power`, shared by every
  loss); `python/rheon/_spec_gradient.py:145-150` ("so steady-state gain matches `1 - lam`").
- **What happens:** Near the fit, one step moves the linear predictor's error `δ` to
  `δ·(1 − g·c·|z|²)` on average, where `g` is the rate and `c = E[∂d/∂η]` is the loss's curvature:
  1 for the squared loss, the share of rows inside the cut for Huber's (about 0.8), `p(1 − p)` for
  the logistic loss (at most 0.25; 0.011 at 1.2% events), the mean count for the Poisson loss, and
  the noise density at the quantile for the quantile loss (which carries the unit 1/target, the
  root of [GRA-02](#gra-02)). With `g → 1 − lam` the fit therefore forgets at `lam^c` a row: its half-life is
  `half_life / c`. For `c < 1` the early phase is worse still, since under `g ≈ 1/t` the error
  shrinks like `t^(−c)`: at `c = 0.011` a start at `p = 0.5` never reaches the base rate in any
  stream length. For `c > 1` the step cap (`step_cap`, `sgd.rs:2501`) stops divergence by turning
  the step into normalised LMS, whose memory is a few rows.
- **Evidence:** `sgd_memory.py`. 30,000 rows, `half_life=500` on a row clock, three standard
  normal features, the intercept jumps at row 15,000; every 25th row is a probe of weight 0 with
  features 0, so its `pred` through the link is the fitted intercept. Share of the jump taken up
  after 1, 2, 4, 8 and 20 half-lives, mean of six seeds; an exponentially weighted fit gives 0.50,
  0.75, 0.94, 1.00, 1.00.

  | loss (curvature `c`) | +1 H | +2 H | +4 H | +8 H | +20 H | intercept before the jump / truth |
  |---|---|---|---|---|---|---|
  | squared (1) | 0.49 | 0.74 | 0.93 | 0.99 | 0.99 | 0.010 / 0 |
  | huber (0.8) | 0.42 | 0.68 | 0.91 | 0.99 | 0.99 | 0.008 / 0 |
  | quantile 0.5, noise sd 1 (0.40) | 0.16 | 0.30 | 0.54 | 0.83 | 0.99 | 0.008 / 0 |
  | logistic, 50% events (0.25) | 0.12 | 0.25 | 0.43 | 0.67 | 0.91 | 0.011 / 0 |
  | logistic, 12% events (0.105) | 0.09 | 0.17 | 0.31 | 0.52 | 0.79 | -1.879 / -2 |
  | logistic, 1.2% events (0.011) | -0.02 | -0.02 | -0.03 | -0.06 | -0.10 | -3.031 / -4.5 |
  | poisson, mean 0.06 (0.066) | 0.06 | 0.12 | 0.21 | 0.33 | 0.51 | -2.629 / -3 |
  | poisson, mean 1.2 (1.3) | 0.61 | 0.80 | 0.94 | 1.02 | 0.98 | 0.001 / 0 |
  | poisson, mean 25 (27) | 1.02 | 1.01 | 0.99 | 1.00 | 0.98 | 2.997 / 3 |

  `sgd_memory_fix.py` runs the same streams with the rate divided by the curvature through
  keywords that exist today (`schedule="inv_scaling"`, `power=1.0`, `learning_rate=1/c`), and
  scores the linear predictor against the truth over rows 5,000 to 15,000 beside `glm`:

  | loss | +1 H, +2 H with rate `1/c` | rms error: default step | rate `1/c` | `glm` |
  |---|---|---|---|---|
  | logistic, 50% events | 0.40, 0.67 | 0.069 | 0.107 | 0.117 |
  | logistic, 12% events | 0.62, 0.85 | 0.286 | 0.157 | 0.156 |
  | logistic, 1.2% events | 0.65, 0.94 | 1.864 | 0.509 | 0.477 |
  | poisson, mean 0.06 | 0.63, 0.85 | 0.610 | 0.203 | 0.216 |
  | poisson, mean 1.2 | 0.53, 0.73 | 0.051 | 0.044 | 0.048 |
  | poisson, mean 25 | 0.53, 0.73 | 0.056 | 0.011 | 0.011 |

  With the curvature in the step the one-step-a-row model has the half-life it was given and the
  accuracy of the factorising `glm`, in every row of the table. (At 50% events the default's
  error is lower on this stationary stretch only because its memory is four half-lives.) On the
  yardstick: at 1.2% events the default's error is 3.9 times `glm`'s, itself an estimate with the
  half-life's standard error; at mean 25, 5.1 times. `ftrl_pa.py` (b), the canonical rare-event
  stream, three seeds: mean prediction over mean true probability 2.64 at `half_life=500` and
  4.70 at 2,000 for `sgd`, against 1.08 and 1.15 for `ftrl` and 1.10 and 1.04 for `glm`.
- **How it got here:** a constant 0.01 for every loss (to 2026-12-11); an earlier review's finding
  that it was tied to neither the half-life nor the feature count, shown on the squared loss;
  commit `7de810e7d` (2026-12-13), which made the step exact for that loss and applied it to all
  six. The step cap (an earlier repair for divergence at large rates) then hides the over-large
  step under Poisson as a quiet loss of memory. `schedule="adagrad"` is no refuge under a
  half-life: its memory in the same test is 0.12 a half-life under the squared loss and 0.05 at
  12% events (`sgd_memory.py`, second block).
- **Since:** the build of 2026-12-13 (read: the pinned default's history; the builds before it
  have the constant step).
- **A better answer:** keep one scalar a target, the decayed mean of the row curvature in the
  standardised coordinates (`p(1 − p)`, the fitted mean, the indicator "inside the cut"), and use
  the gain `1 / (c̄·(1 + lam·W/u))`, capped as now. This is the scalar Gauss-Newton step; the table
  above shows it restores both the half-life and `glm`'s accuracy with no new state beyond that
  scalar. For the quantile loss the curvature is the residual density at the fit, see [GRA-02](#gra-02).
  Until then the docstring's sentence about `1 - lam` should say "under `loss="squared"`".
- **Checked:** run (newest build); derived (the contraction); read (`pinned.rs`, `sgd.rs`)
- **The lead's note:** Also filed as [DFL-03](CROSS-CUTTING.md#dfl-03); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gra-01). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_more.py`: on 1% events under a half-life of 500, `sgd(loss="logistic")` predicts a mean rate of 3.3% to 3.4% in three seeds, every row served, where `glm` predicts 1.0% to 1.2%; identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="gra-02"></a>
#### GRA-02: under the sign-valued losses (`quantile`, `epsilon_insensitive`) `sgd`'s step is an absolute amount of the target, with no scale in it: 18 to 260 noise standard deviations of error on a target in units of 1e-4, nothing learned in 20,000 rows at units of 100, and at unit scale an error that grows as the noise shrinks

- **Kind:** theory, implementation, accumulated decision
- **Severity:** High. A default (`sgd(loss="quantile", quantile=...)`, with or without a
  half-life) serves predictions tens to hundreds of noise standard deviations off on a target in
  return-sized units and predicts the unconditional level on a target in price-sized units.
- **Where:** `crates/rheon-core/src/sgd.rs:1984-1991` (`d` is `1{y < p} − tau` or a sign);
  `sgd.rs:4461-4467` (the target's spread multiplies the clip and AdaGrad's epsilon only, and
  only under the squared and Huber losses, `in_target_units`, `sgd.rs:2446`); `sgd.rs:4504-4513`
  (the rate takes no scale); the module text's own sentence that these losses' `learning_rate` is
  in the target's units; `python/rheon/_spec_gradient.py:129-138`.
- **What happens:** With `|d| ≤ 1`, a step moves each standardised coefficient by at most the
  rate times a standardised feature, so the rate is a distance in the target's unit a row. The
  defaults (0.01 without decay; `1 − lam` under a half-life, 0.0014 at 500) are therefore right
  for one size of target. Too large against the noise and the fit jitters by about
  `sqrt(rate · noise scale)`; too small against the signal and the fit never arrives. Even at one
  target unit the error measured in noise standard deviations depends on how small the noise is
  against that unit, because the stationary jitter is set by the rate over the residual scale.
- **Evidence:** `sgd_units.py`. The canonical linear stream (20,000 rows, three unit features,
  noise sd 1), the target multiplied by a unit; RMSE of `pred` against the conditional quantile
  it aims at, rows 4,000 on, in noise standard deviations (predicting the unconditional level
  scores 1.50; the squared and Huber losses score 0.149 and 0.139 without decay and 0.0569 and
  0.0534 at `half_life=500` in every column).

  | loss, schedule | y × 1e-4 | y × 1e-2 | y × 1 | y × 100 | y × 1e4 |
  |---|---|---|---|---|---|
  | quantile 0.5, default, no decay | 130 | 1.57 | 0.123 | 1.14 | 1.50 |
  | quantile 0.9, default, no decay | 229 | 1.85 | 0.093 | 1.47 | 2.02 |
  | epsilon-insensitive, default, no decay | 260 | 2.78 | 0.167 | 0.85 | 1.50 |
  | quantile 0.5, default, `half_life=500` | 18.1 | 0.448 | 0.048 | 1.43 | 1.51 |
  | quantile 0.9, default, `half_life=500` | 30.1 | 0.404 | 0.056 | 1.90 | 2.02 |
  | epsilon-insensitive, default, `half_life=500` | 35.9 | 0.655 | 0.068 | 1.36 | 1.51 |
  | quantile 0.5, `learning_rate = 0.01 × unit`, no decay | 0.123 | 0.123 | 0.123 | 0.123 | 0.123 |

  The last row shows the mechanism: scaling the rate with the target makes the fit unit-free to
  three digits. At a fixed target unit (target sd about 1.5), the noise made smaller, quantile 0.5
  at the defaults against the solve-based `quantile` model (0.018 without decay and 0.073 at
  `half_life=500` at every noise level):

  | noise sd | 1 | 0.3 | 0.1 | 0.03 |
  |---|---|---|---|---|
  | `sgd`, no decay | 0.123 | 0.218 | 0.379 | 0.735 |
  | `sgd`, `half_life=500` | 0.048 | 0.083 | 0.142 | 0.256 |

  So on a well-explained target the default errs by 0.26 to 0.74 noise standard deviations even at
  unit scale, 3.5 to 40 times the solve-based model's error.
- **How it got here:** plan entries 202 and 207 put the tube in the target's spread after a
  target in thousandths "never left a tube of 0.1"; plan entry 278 put the clip and AdaGrad's
  epsilon there; the rate, which has the same unit for these losses, was documented instead
  ("target over squared feature units for quantile and epsilon-insensitive losses"), and the
  equivariance test multiplies `learning_rate` by the target's scale, so it holds to the bit and
  never exercises a default off unit scale.
- **Since:** every build checked by the area that first reported it (builds of 2026-12-13 and the
  newest give identical numbers there); here run under the newest only.
- **A better answer:** the curvature of the pinball loss at the fit is the residual density at
  the quantile, about `1 / (2.5 · s)` for a residual of robust scale `s`. The model already keeps
  a decayed median-absolute-residual sketch for the Huber loss; keep it for these two losses and
  take the step `rate · s · d`, which is [GRA-01](#gra-01)'s rule for this loss and makes both the unit and
  the noise level drop out. The target's own spread `s_y` (already kept for the tube) removes the
  unit but not the second table's dependence on the noise.
- **Checked:** run (newest build); read (`sgd.rs`, the builder)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-gra-02). In the released 2.2.0.

<a id="gra-03"></a>
#### GRA-03: AdaGrad's `learning_rate` in `sgd` is a distance in the target's unit under every identity-link loss, the squared loss included: the default 0.01 learns nothing on a target in units of 100 and errs by 0.8 to 8 noise standard deviations in units of 1e-4

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. `schedule="adagrad"` is not the default, but it is the schedule the
  docstring's notes and the other findings on the default step point a user to, and its own
  default rate is wrong off unit scale and slow at it.
- **Where:** `crates/rheon-core/src/sgd.rs:2527-2530` (`adagrad_step`: `lr / (√G + eps) · g`);
  `sgd.rs:4467` (only `eps` is multiplied by the target's spread);
  `python/rheon/_spec_gradient.py:134` ("coefficient units under `"adagrad"`").
- **What happens:** `g / √G` has no unit, so a coordinate moves by at most `lr` a row and by about
  `lr / √t` after `t` rows: the rate is a distance in standardised-coefficient units, which are
  the target's. Under a half-life the sums decay, so the step settles near `lr · √(1 − lam)` a
  row whatever the gradient's size.
- **Evidence:** `sgd_units.py`, same stream and metric as [GRA-02](#gra-02), `schedule="adagrad"` and every
  other keyword at its default:

  | loss | decay | y × 1e-4 | y × 1e-2 | y × 1 | y × 100 | y × 1e4 |
  |---|---|---|---|---|---|---|
  | squared | none | 0.831 | 0.146 | 0.494 | 1.49 | 1.51 |
  | squared | `half_life=500` | 8.47 | 0.288 | 0.168 | 1.48 | 1.51 |
  | quantile 0.5 | none | 2.78 | 0.167 | 0.471 | 1.49 | 1.51 |
  | huber | none | 1.71 | 0.149 | 0.014 | 0.032 | 0.032 |

  1.50 is the score of the unconditional mean. At unit scale the squared-loss fit is still at
  0.494 after 20,000 rows, 3.3 times the constant-rate default and 37 times the exact fit
  (0.0135). The Huber row is rescued by its refit of the first rows, which hands AdaGrad a
  converged start; it shows what the step alone costs the other losses.
- **How it got here:** plan entry 278 scaled AdaGrad's epsilon by the target's spread and left the
  rate; the equivariance test passes `learning_rate=0.01 * c`.
- **Since:** not checked on older builds.
- **A better answer:** multiply AdaGrad's rate by the target's running spread under the identity
  link (the model keeps it already for the squared and Huber losses), and choose the default in
  those units; under the log and logit links the coefficient is unit-free and the rate can stay.
- **Checked:** run (newest build); read (`sgd.rs`)

<a id="gra-04"></a>
#### GRA-04: default `krls` withholds every prediction, and learns nothing, until its automatic scale is known to its precision bound; on persistent features that is 8% of a 40,000-row stream at an autocorrelation of 0.99 and 61 to 72% at 0.999

- **Kind:** accumulated decision, theory
- **Severity:** High. A default (`gamma` unset) on features that are ordinarily persistent (levels,
  spreads, smoothed signals) serves nothing for thousands to tens of thousands of rows, where the
  same model with any explicit `gamma` serves from the first rows at the same accuracy.
- **Where:** `python/rheon/_spec_krls.py:74-80` (`scale_precision`, default 0.25: "Opening rows
  before the freeze withhold predictions with `not_identified` and admit zero atoms");
  `crates/rheon-core/src/krls/scale.rs` (the block-quantile freeze; not read line by line).
- **What happens:** With `gamma` unset the kernel's per-feature scale is frozen once the standard
  error of its logarithm, measured so as to allow for serial dependence, is under 0.25. Until
  then the model predicts nothing and stores nothing. The number of rows that takes grows with
  the features' memory, roughly as `1 / (1 − phi)`. The bound guards against a mistaken
  bandwidth; but a bandwidth off by a factor of `e^0.25` or even 2 costs a kernel fit little,
  while a withheld row costs the whole prediction, and the rows before the freeze are not even
  kept to be learned afterwards.
- **Evidence:** `krls_persist.py`. Three AR(1) features of stationary sd 1,
  `y = sin(2 x0) + x1 x2 + 0.1 e`, 40,000 rows, no decay, two seeds; RMSE against the true
  function over the last 5,000 rows.

  | `phi` | first served row (newest build) | rows withheld | tail RMSE, default | tail RMSE, `gamma=1/3` (serves from row 1) | build of 2026-12-13: first served row, tail RMSE |
  |---|---|---|---|---|---|
  | 0.9 | 320, 448 | 0.8%, 1.1% | 0.411, 0.248 | 0.190, 0.206 | 32, 44; 0.557, 0.391 |
  | 0.99 | 3,072, 3,328 | 7.7%, 8.3% | 0.196, 0.317 | 0.267, 0.340 | 32, 43; 1.159, 1.313 |
  | 0.995 | 8,192, 6,656 | 20.5%, 16.6% | 0.234, 0.294 | 0.410, 0.344 | 32, 43; 1.228, 1.338 |
  | 0.999 | 28,672, 24,576 | 71.7%, 61.4% | 0.139, 0.139 | 0.158, 0.106 | 32, 43; 1.239, 0.969 |

  Every withheld row carries `not_identified`; no warning is raised. In the earlier script's
  12,000-row streams (`old/krls_serial.py`) the newest build serves no row at all at 0.999 in
  four seeds of four. Once it serves, the default is as accurate as the hand-set bandwidth, so
  the repair did fix the wrong freeze of the build of 2026-12-13 (errors of 1.0 to 1.3 there,
  the size of the target's own spread).
- **How it got here:** raw-unit bandwidth (to 2026-12-11) → a scale frozen from fourth moments at
  about row 32 (2026-12-13, answering a unit finding) → an earlier review's finding that the
  freeze trusted an independent-rows standard error on persistent features → a freeze that waits
  for a dependence-aware bound (commit `8cdb2bd08` and after). Each step answered the stream of
  the finding before it; the last one converted a wrong answer into no answer, under the
  repository's rule that an unidentified fit is withheld.
- **Since:** the newest build; the build of 2026-12-13 serves early and is wrong instead.
- **A better answer:** serve and learn from the first rows on a provisional scale and correct it
  rather than wait for it. Two ways that keep the state bounded: (a) hold the opening rows (the
  dictionary is capped at 100 atoms; a ring of a few hundred rows is the same order of bytes),
  fit on the running robust scale, and rebuild the dictionary from the ring at each doubling of
  the rows until the bound is met; or (b) freeze as early as before for serving, keep the
  sketches, and re-freeze with a rebuild whenever the scale estimate has moved by more than the
  drift factor. Either removes the withheld stretch and also answers [GRA-07](#gra-07).
- **Checked:** run (newest build and the build of 2026-12-13)
- **The lead's note:** Also filed as [OUT-07](CROSS-CUTTING.md#out-07); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gra-04). The entry's "since" is too late: the 2.2.0 build behaves identically, so this is in a release. The withheld share varies widely by seed (41% to 96% at an autocorrelation of 0.999). After the freeze the model raised its scale-drift warning in two of fifteen default runs on stationary streams, so the wait does not always buy a scale that then holds. In the released 2.2.0.

<a id="gra-05"></a>
#### GRA-05: `fm` has none of the unit repairs its siblings received: the pair terms' gradient is multiplicative in the latents and grows with the fourth power of the features' scale, the target's unit sets the rate, and `half_life` changes nothing in the fit

- **Kind:** implementation, accumulated decision
- **Severity:** High. At the defaults features with a standard deviation of 4 (other areas'
  runs on a noisier stream saw it at 3) give served predictions tens of thousands of noise standard deviations off, with no
  reason code; in the newest build only (the model is in no release).
- **Where:** `crates/rheon-core/src/fm.rs:30-35` (the gradient on raw `x`; line 34, the latent's gradient
  `d·ω·(x_i s_q − v_iq x_i²)`), `fm.rs:61-66` ("Only the weight decays");
  `python/rheon/_spec_fm.py:39-45` (`learning_rate=0.01`, `schedule="constant"`, `init_std=0.1`,
  `clip_gradient=1e3`, no `standardize`).
- **What happens:** Three separate things. (1) The linear part is LMS with a fixed rate, stable in
  mean square only while `rate · E|x|²` is well under 1. (2) Each latent's step is its own value
  times `rate · d · x_i x_j`-sized factors: a random multiplicative recursion, which contracts
  while those factors are small and grows without bound once their spread is not, so the edge
  moves with the fourth power of the features' scale and with the residual's size; the
  per-coordinate clip bounds a step, not the recursion. This is why the runaway appears with
  latents started at 1e-6, on a target with no interaction in it. (3) The residual enters in the
  target's unit while the initial latents are 0.1 whatever the target, so the pair terms start
  at about 0.01 in absolute units. And `half_life` reaches only `weight_sum` and the first-rows
  gate under the default schedule.
- **Evidence:** `fm_check.py`, 20,000 rows, three standard normal features, noise sd 1, no decay;
  RMSE of `pred` against the true mean, rows 4,000 on, in noise sds.

  | features × s (linear target) | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|
  | `rate · E\|x\|²` | 0.04 | 0.13 | 0.28 | 0.49 |
  | default | 0.150 | 0.277 | 0.432 | 54,400 |
  | `init_std=1e-6` | 0.149 | 0.277 | 0.432 | 54,300 |

  On a target with a real interaction (`y = 0.3 + x1 − 0.5 x2 + x1·x2 + e`): default 0.216,
  `learning_rate=0.001` 0.066, `schedule="adagrad"` 0.39, `sgd` (no pair term) 1.03, `ewridge`
  given the product as a column 0.021. So at unit scale the model does learn the interaction,
  with ten times the squared error of a rate a tenth the size and a hundred times that of the
  exact fit on the same terms. Fed raw against standardised by hand
  with the full-sample moments (same target): features × 3: 33,600 against 0.187; features ×
  0.1: 1.07 against 0.187; target × 100: 21.8 against 0.187; target × 1e-3: 0.161 against 0.187.
  `half_life=50` against `inf`: the largest difference in `pred` from row 1,000 on is exactly 0.
- **How it got here:** plan entry 813 (2026-12-19) matched a reference package's factorization
  machine row for row with that package's defaults, six days after `sgd`'s own default step was
  replaced and long after `sgd` standardised by default; its convergence registration is the
  row-for-row match to that package, which shares the instability.
- **Since:** the newest build (the model is new).
- **A better answer:** standardise features with `sgd`'s scaler and the target by its running
  spread (the hand-standardised column above), report in raw units; take the linear part's step
  from `sgd`'s rule; and bound the latent recursion itself, for instance by normalising the
  row's step so that the row's own prediction moves by at most its residual (the cap `sgd`
  already applies), which a per-coordinate clip does not do.
- **Checked:** run (newest build); read (`fm.rs` module text, the builder)
- **The lead's note:** Also filed as [DFL-02](CROSS-CUTTING.md#dfl-02), [ARC-02](CROSS-CUTTING.md#arc-02) and [OUT-02](CROSS-CUTTING.md#out-02); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gra-05). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_more.py`: at a feature unit of 1 the root mean square error is 1.006 noise standard deviations, at 3 it is 1.09, at 10 it is 2.6e5 with every row served, and at 0.01 it is 1.215 where no model scores 1.216; the 2.2.0 build has no such builder. On `main` only, in no release.

<a id="gra-06"></a>
#### GRA-06: `pa` at its defaults follows the noise: its predictions are 1.07 noise standard deviations from the true mean on a linear stream (the unconditional mean scores 1.50, the exact fit 0.057), the same at every half-life, and the cap `c` that would damp it is in the target's unit

- **Kind:** theory, accumulated decision
- **Severity:** Medium. Not wrong as the algorithm, but as a default regression on a noisy target
  its error is 19 times the exact fit's and does not shrink with more rows, and the one
  parameter that controls it has the wrong unit for any target not of order 1.
- **Where:** `python/rheon/_spec_gradient.py:851-866` (`pa`: `mode="pa1"`, `c=1.0` "in target units",
  `eps=0.01` in units of the target's spread, `average=False`).
- **What happens:** A passive-aggressive step projects the coefficients onto the row's own
  hyperplane (to within `eps`), limited by `c`. With a tube of a hundredth of the target's spread
  nearly every noisy row is "aggressive", so each step fits that row's noise; nothing averages.
  `pa1`'s cap turns the step into a sign step of size `c`, so on a target whose residuals are
  far above `c` it becomes a slow sign-SGD (and happens to work well), and far below `c` it never
  binds. The coefficients do not decay, so `half_life` moves no prediction.
- **Evidence:** `ftrl_pa.py` (a), the canonical linear stream (noise sd 1), RMSE against the true
  mean, rows 4,000 on, in noise sds; identical to the digits shown at `half_life=500` and `inf`
  except where two numbers are given:

  | spec | y × 1 | y × 1e-4 | y × 100 | y × 1e4 | x × 1e-3 |
  |---|---|---|---|---|---|
  | `pa()` | 1.07 | 1.15 | 0.165 | 0.873 | 1.07 |
  | `pa(mode="pa")` | 1.15 | 1.15 | 1.15 | 1.15 | 1.15 |
  | `pa(mode="pa2")` | 0.964 | 0.964 | 0.964 | 0.964 | 0.964 |
  | `pa(average=True)` | 0.078 / 0.022 | 0.080 / 0.025 | 0.069 / 0.023 | 0.909 / 1.17 | 0.078 / 0.022 |
  | `ftrl(loss="squared")` | 0.151 / 0.066 | the same | the same | the same | the same |
  | exact EW least squares | 0.057 / 0.0135 | | | | |

  The features' unit is handled (standardised); the target's is not, for `pa1` only.
- **How it got here:** the reference packages' defaults (`pa1`, `c = 1`); plan entries 202 and 207
  restated `eps` in the target's spread; `c` was documented as being in target units instead.
- **Since:** every build, by the earlier area's run; here the newest only.
- **A better answer:** read `c` in units of the residual's running robust scale and default it
  small (the y × 100 column is the default at `c` equal to 0.01 target units: 0.165), or default
  `average=True`, which is within 1.4 to 1.6 times the exact fit here; and say in the docstring
  that `half_life` does not age a passive-aggressive fit.
- **Checked:** run (newest build)
- **The lead's note:** Also filed as [DFL-06](CROSS-CUTTING.md#dfl-06); counted once, here.

<a id="gra-07"></a>
#### GRA-07: after `krls` freezes its automatic scale, a change in a feature's spread leaves the kernel on the old scale for good: one warning, every row served, and an error equal to the target's own spread

- **Kind:** accumulated decision
- **Severity:** Medium. Needs a feature whose spread changes after the freeze (a volatility
  regime, a quiet opening); the model then serves a fit that explains nothing, behind a single
  warning.
- **Where:** `python/rheon/_spec_krls.py:81-86` (`scale_drift_factor`: a one-time warning past a
  variance ratio of 4) and lines 240-243.
- **What happens:** The frozen scale is never revised; the drift monitor only warns.
- **Evidence:** `krls_persist.py` (b): three independent features with spread 0.1 for the first
  200 rows and 1 afterwards, 8,000 rows. RMSE against the true function over the last 2,000 rows:
  1.166, against a spread of the true function of 1.182 (an explicit `gamma=1/3` gives 0.23 on
  the same kind of stream in `old/krls_freeze.py`). 0.5% of rows withheld. One warning names the
  feature and the ratio 4.22; the build of 2026-12-13 gives 1.167 with no warning.
- **Since:** the build of 2026-12-13 (the warning is new since).
- **A better answer:** on a confirmed drift, re-estimate the scale and rebuild the dictionary
  (the second option under [GRA-04](#gra-04)), or at the least stop serving with a reason code: the rule
  that withholds an unidentified fit before the freeze should not serve a known-misscaled one
  after it.
- **Checked:** run (newest build and the build of 2026-12-13)

<a id="gra-08"></a>
#### GRA-08: the bandit's confidence width covers the noise but not the prior's pull on the coefficients; when context explains much more of the reward than the noise does, both default policies keep choosing the worse arm on a third or more of the rounds

- **Kind:** theory, accumulated decision
- **Severity:** Medium. A closed loop in which a context effect common to all arms is tens of
  noise standard deviations (a reward that the context largely determines). The better arm and
  its margin are the same on every round, yet the worse arm is pulled on 39% of late rounds, where
  it is 1% without the common effect. Worse than in the build of 2026-12-13 (7% of late rounds).
- **Where:** `python/rheon/_spec_bandit.py:80-101` (`alpha` and `ridge`; `ridge`, default 1.0: "per-arm prior precision in
  pseudo-rows ... applied as `ridge * I` in pooled standardized context coordinates and never
  decayed"; `alpha="auto"`: a simultaneous Student-t quantile times `sigma_hat`).
- **What happens:** Each arm's coefficients are shrunk toward zero by one pseudo-row, so an arm
  with `n` pulls predicts with a bias of about `u'θ / (n + 1)`, `θ` the arm's true standardised
  slopes. A confidence bound for ridge regression has two terms, the noise term
  `σ · quantile · sqrt(u' A⁻¹ u)` and the prior term `sqrt(ridge) · ‖θ‖ · sqrt(u' A⁻¹ u)`; the
  width here has the first only. When `‖θ‖` is far above about two noise standard deviations the
  second dominates and the score is no longer an upper bound. The biases of two arms cancel only
  when their pull counts are equal, so the comparison keeps sending pulls to whichever arm has
  fewer: the policy is driven toward equal shares instead of toward the better arm.
- **Evidence:** `old/bandit_snr.py` and `bandit_common.py` (closed loop through the public
  interface, 2 arms, 2 standard normal context features, noise sd 1, reward = arm intercept
  (0, 0.5) + S·(x0 − x1) + noise, 3,000 rounds). Share of pulls on the worse arm, all rounds
  (rounds 1,500 to 3,000):

  | policy | S = 0 | S = 10 | S = 100 |
  |---|---|---|---|
  | `linucb` default, newest build (5 seeds) | 0.026 (0.010) | 0.044 (0.013) | 0.391 (0.389) |
  | `linucb` default, build of 2026-12-13 (5 seeds) | 0.048 (0.029) | 0.045 (0.024) | 0.137 (0.071) |
  | `linucb` default with `ridge=1e-6` (3 seeds) | 0.029 (0.011) | | 0.021 (0.007) |
  | `linucb`, `alpha=2` (3 seeds) | 0.025 (0.015) | | 0.029 (0.020) |
  | `linucb`, `alpha=0` (3 seeds) | 0.014 (0.000) | | 0.971 (0.977) |
  | `lints` default (3 seeds) | 0.035 (0.011) | | 0.340 (0.328) |

  Removing the prior restores the S = 0 behaviour exactly where the default fails, which
  identifies the prior as the cause. Why an explicit `alpha=2` also escapes was not established
  (a lead: the width under a numeric `alpha` may read a residual scale that still counts the
  prior's misfit, which would act as the missing term by accident).
- **How it got here:** an absolute `ridge` and `alpha` (to 2026-12-11); standardised contexts, a
  ridge in pseudo-rows and an estimated noise scale (2026-12-13); an earlier review's finding
  that the noise scale counted the prior's misfit, so exploration widened with a common effect;
  the exact residual sum of squares and the Student-t width (commit `8cdb2bd08` and plan entry
  802). Taking the misfit out of the noise scale was right for the noise term and removed the
  only thing that had been standing in for the prior term.
- **Since:** the newest build in this size; the build of 2026-12-13 shows a third of it.
- **A better answer:** shrink each arm toward the pooled coefficients of all arms rather than
  toward zero (a common effect then costs no bias at all, and the prior acts only on what
  differs between arms, which is what the choice depends on); or keep the zero prior and add
  the prior term to the width with the fitted `‖θ̂_a‖`.
- **Checked:** run (newest build; the build of 2026-12-13 from that run's saved output); derived
  (the two-term bound)

### Earlier findings rechecked (GRA)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| GLM-01 | fixed | run (`ftrl_pa.py` b) | default `ftrl` on 1.6% events: mean prediction over mean truth 1.09, 1.08, 1.15 at half-lives 50, 500, 2,000; 1.28 with no decay |
| GLM-03 | fixed in part | run (`sgd_units.py`, `sgd_memory.py`) | exact for the squared loss (0.0569 against 0.0568); the replacement misfits every other loss ([GRA-01](#gra-01)) |
| TREE-02 | fixed | run (`old/bandit_equiv.py`, `old/tree02_logged.py`) | no round differs under reward × 1e-6 to 1e6 or + 1e6 |
| CEN-01 | fixed | run (`old/cen01_bandit_ridge.py`) | slope ratio 1.0032 at every feature unit from 1 to 1e-4 |
| CEN-02 | fixed | run (`old/cen02_krls.py`) | tail error 0.518 at every feature spread from 1e-3 to 1e3 |
| GLF-01 | fixed | run (`ftrl_pa.py` b) | 1.09 at about 1.2 events a window (half-life 50, 1.6% events); the 0.7-event case itself not rerun |
| GLF-02 | stands | run (`ftrl_pa.py` c) | separable rows: slope 25.2 and 18.6 at half-lives 100 and 500 against 7.9 without decay, still rising at row 20,000; every row served. Low |
| GLF-05 | fixed | run (`ftrl_pa.py` a) | 0.151 at every target and feature unit under the default `standardize`; `standardize=False` remains unit-bound, as documented (117 at y × 1e-4) |
| GLF-06 | not rechecked | | |
| BKR-01 | fixed in part | run (`krls_persist.py`, `old/krls_serial.py`) | the wrong freeze is gone; it is replaced by withholding ([GRA-04](#gra-04)), and a spread change after the freeze still ruins the fit ([GRA-07](#gra-07)) |
| BKR-02 | worse | run (`old/bandit_snr.py`) | worse-arm share at S = 100: 0.391 against 0.137 ([GRA-08](#gra-08)) |
| BKR-03 | fixed | run (`old/krls_freeze.py` a) | first prediction between rows 30 and 96 for every law, the outlier, the rare-event and the constant feature included |
| BKR-04 | fixed | run (`old/bandit_regret.py`) | default `linucb` cumulative regret 130.5 (five seeds) against 189.7 in the build of 2026-12-13, where fixed `alpha` of 1 and 2 gave 119 and 132; the fixed-`alpha` grid was not rerun under the newest build |
| BKR-05 | fixed | run (`old/krls_freeze.py` d) | `kernel="poly"`: tail error 0.4804 at shifts 0, 10 and 1,000 |

### Checked and found sound (GRA)

- `sgd()` under the squared and Huber losses: unit-free in the target (five units from 1e-4 to
  1e4, identical to three digits) and equal to exact EW least squares at `half_life=500`
  (0.0569 against 0.0568 noise sds); its memory after a level jump is the half-life (0.49, 0.74,
  0.93 at one, two and four half-lives). `sgd_units.py`, `sgd_memory.py`, `ftrl_pa.py`.
- `ftrl(loss="squared")` at the defaults is free of the target's and the features' units (0.151
  in seven unit combinations), at 2.7 times the exact fit's error. `ftrl_pa.py`.
- `ftrl` (logistic) on rare events under a half-life is calibrated to within 9 to 15% and has
  the lowest log loss of `ftrl`, `sgd` and `glm` at the shortest half-life. `ftrl_pa.py`.
- `knn_regressor` equals scikit-learn's `KNeighborsRegressor` fitted on the window's previous
  rows, exactly under `weights="uniform"` and to 5e-13 under `"distance"`, both with
  `scale=[1, 1, 1]` and at the default scale (features divided by their population standard
  deviation over the window; the docstring's equality holds on the scaled features).
  `knn_exact.py`.
- `knn_regressor` at the defaults is free of the features' units (0.612 in five unit
  combinations); its cost is linear in the window (2.5 and 27.6 CPU microseconds a row at 100
  and 1,000 rows, three features); a window past the state cap is refused when the spec is
  built, naming the bytes. `knn_check.py` (b), (c).
- The bandit's recommendations are unchanged to the round under changes of the reward's and the
  features' units and levels. `old/bandit_equiv.py`.
- `krls` at the defaults is free of the features' units and, once its scale is frozen, as
  accurate as a hand-set bandwidth on stationary features; it is chunk-invariant to the bit with
  `gamma` unset. `old/cen02_krls.py`, `krls_persist.py`, `old/krls_freeze.py` (c).

### Leads not confirmed (GRA)

- Why `linucb` with an explicit `alpha=2` escapes [GRA-08](#gra-08) while `alpha="auto"` (a quantile near
  2.2) does not, and why `alpha=0` locks onto the worse arm (0.97): reading which residual scale
  each path multiplies would settle it.
- `sgd` with `schedule="inv_scaling"` given explicitly and no decay (rate 0.01, power 0.5) scores
  0.218 under the squared loss, worse than the constant default's 0.149 and 16 times the exact
  fit's 0.0135; whether an explicit schedule should inherit rate 1 as the decay default does was
  not examined.
- `ftrl` with no decay reads 1.6% events 28% high (mean prediction over mean truth 1.28, three
  seeds, 40,000 rows) where `glm` reads 4% high; not sized against its standard error.
- `fm`'s exact stability edge was located only between feature scales of 3 and 4 on one stream;
  the multiplicative recursion of the latents was reasoned, not derived in closed form.
- `krls` with `kernel="linear"` and `ridge=1` in raw units, and one target's nulls starving
  another in `krls`, were reported by other areas and not rerun here.
- `knn_classifier`, `knn_regressor(aggregation="rbf")`, `knn` under `half_life` and under
  `window_size` on an irregular clock were not run.
- `pa`'s predictions were compared between `half_life=500` and `inf` to three digits only, not
  to the bit.

<a id="area-frs"></a>
## Forests, trees, rules and tree ensembles (FRS)

### Coverage (FRS)

Read at `bf97942`: `crates/rheon-core/src/sgt.rs` (the statistics, the split test and the update
path, about half the file), `leaf_linear.rs` (the perceptron and ridge leaves, the adaptive
selector, about a third), `hoeffding_tree_regressor.rs` (the split attempt and the Kish schedule),
`hoeffding_tree_regressor/qo.rs` (the child floor), `amrules.rs` and `amf/regressor.rs`,
`amf/classifier.rs` (every place a weight or a count enters, by search), and the builders'
docstrings for `sgt_*`. Not read: `hat/`, `arf/`, `ensemble/` (bagging, boosting and the new
`base.rs`, `wired.rs`, `refit_member.rs`, `krls_member.rs`), `hst.rs`, `rcf.rs`, the drift
modules; these were exercised by runs only. Ran, under the newest build: every model of the area
(`hoeffding_tree_regressor`, `hoeffding_tree_classifier`, `hat_*`, `arf_*`, `amf_*`, `sgt_*`,
`amrules`, `online_bagging`, `online_boosting`, `half_space_trees`, `random_cut_forest`) on a
planted piecewise function (three regions on `x0`, two of them linear in another feature, noise
sd 1, 20,000 rows, four features) and a planted two-feature class rule with 15% label noise,
under seven constant weights; null streams; target and feature units; river's regressors and
its `SGTRegressor` on the same streams. Dated the effects under the builds of 2026-12-11,
2026-12-13 and 2.2.0 where the builder exists there (`sgt_*` and `amrules` have no Python builder
before 2026-12-19, so they exist in the newest build only). Reran six scripts of earlier findings
under the build of 2026-12-13 and the newest. Not covered: drift adaptation (HAT, ARF, the
alternates of plan entry 784), leaf intervals beyond the rerun, the anomaly scores' ordering
beyond the rerun, memory per group, saved states.

### How this area got here (FRS)

The plain Hoeffding trees are the oldest part; the wave of 2026-12-08 to 2026-12-09 added the
shared linear leaf (plan entry 621), stochastic gradient trees (619), model rules (620), the
aggregated Mondrian forest (617) and the online bagging and boosting wrappers (618) to the core in
two days, each written close to its river counterpart, with river's defaults (`gamma = 1`,
`lambda_value = 0.1`, a leaf learning rate of `0.01`, a leaf ridge of `1`, a Dirichlet prior of
`0.5`, an aggregation step of `1`). Their Python builders followed on 2026-12-19 (after the 2.2.0
tag of 2026-12-17), so `sgt_*` and `amrules` have never been in a release. Between the two dates
the repository settled what a weight means in a tree: plan entry 606 ("Hoeffding trees under
weights and decay") and its second wave, entry 695, put Kish's size `W^2 / sum(w^2)` in the
Hoeffding bound, the grace schedule, the child floor and the rules' expansion test, on the stated
ground that a weight's scale is no evidence; the explanation page on warm-up says the same of
every `min_weight` gate ("multiplying every weight by a constant does not move it"). The plan's
list of deferred items from the review of 2026-12-12 names the two leftovers in one line: the
linear leaf's internal weight scaling and an option for the gradient trees.

The sum today, measured: the part that entry 606 reached is free of the weights' unit to rounding
(mean-leaf regression trees, the classifier tree, `half_space_trees`), and the earlier High
findings on the trees are repaired in the newest build (the stalled schedule under growing
weights, the stump after one gross value, the leaf interval going null, the learned limits
blinded by one value). The part it did not reach still reads a weight as a count of rows, and
that part is on the default path of every tree regressor (the default leaf is the adaptive
perceptron), is the whole of `sgt_*`, and is the aggregation of `amf_*`. A constant factor on the
weights therefore changes the served predictions of every regressor here and of `sgt_classifier`
and `amf_classifier`, from 16% more error (the default tree) to a constant prediction or worse
than chance (`sgt_*`). Three
further defects are independent of weights: `sgt_regressor`'s `gamma` is in the target's squared
unit, the Mondrian forests cut in raw feature units, and the ridge leaf serves isolated
predictions tens of noise sds off just after a split.

### Findings (FRS)

<a id="frs-01"></a>
#### FRS-01: `sgt_regressor` and `sgt_classifier` read the weight sum as a row count in the schedule, the test and the penalty: a constant weight of 0.01 freezes the prediction at its start and a weight of 100 splits pure noise on every attempt

- **Kind:** theory, implementation, accumulated decision
- **Severity:** High. A categorical failure (a constant prediction; log loss worse than chance)
  under an ordinary weight column (inverse variances, sizes, notional), and the model is about to
  have its first release.
- **Where:** `crates/rheon-core/src/sgt.rs:1014` (`grace_period` compared with the leaf's weight
  sum), `:1036` (`total_w > 1.0`), `:705` (the split penalty `2 * gamma / total_w`), `:1079-1081`
  (`f_stat = total_w * mean^2 / var` on `(1, total_w - 1)` degrees of freedom). Builders
  `sgt_regressor`, `sgt_classifier`; keywords `grace_period`, `gamma`, `delta`, `weight`.
- **What happens:** the mean loss change and its variance are weighted moments, which a factor on
  the weights leaves alone; the three places above then use the weight sum `W` where a number of
  observations is meant. With every weight `c`, attempts come every `200 / c` rows, the F
  statistic and its degrees of freedom are `c` times what the rows support, and the penalty per
  row is `1 / c` times the one asked for. At `c = 0.01` no attempt is ever significant at
  `delta = 1e-7`, so the leaf never takes even its first Newton step and every row is served
  `init_pred`. At `c = 100` a 2-row leaf is tested as 200 rows, every attempt passes and the tree
  chases noise.
- **Evidence:** `wscale.py` (planted stream, second-half error against the planted function;
  the best constant has rmse 2.012, the Bayes log loss is 0.4227) and `sgt_null.py` (a stream
  with nothing to find: `y = 0.2 + N(0,1)`, label `b` with probability 0.3, entropy 0.6109),
  newest build, all settings default but `weight`:

  | constant weight | regressor rmse, planted | classifier log loss, planted | regressor rmse on the null stream (truth 0.2) | value changes in 20,000 null rows | classifier log loss, null |
  |---|---|---|---|---|---|
  | 0.01 | 2.035 (every row served 0) | 0.6931 (every row served 0.5) | 0.200 (served 0) | 0 | 0.6931 |
  | 0.1 | 0.686 | 0.6898 | 0.200 (served 0) | 0 | 0.6192 |
  | 1 | 0.423 | 0.4402 | 0.040 | 51 | 0.6128 |
  | 10 | 0.325 | 0.4589 | 0.258 | 18,115 | 0.6386 |
  | 100 | 0.977 | 0.8109 | 0.484 | 19,699 | 0.7752 |
  | 10,000 | not run | not run | 0.904 | 19,999 | 1.9053 |

  On the null stream the right answer has rmse 0 and log loss 0.611; at a weight of 100 the
  regressor's error is 0.48 of the noise sd (68 standard errors of a mean of 20,000 rows) and the
  classifier's probabilities range from 0.006 to 0.991. Setting `grace_period = 200 c` and
  `gamma = c` by hand does not restore the unit-weight fit (rmse 1.27 with two distinct
  predictions at `c = 0.01`; 67 distinct predictions in the last 5,000 rows against 15 at `c = 100`, `sgt_units.py`), which isolates
  the test statistic as the third carrier.
- **How it got here:** the model was written on 2026-12-09 (plan entry 619) from the published
  algorithm, where every row has weight 1 and `W` is the row count. Plan entries 606 and 695 then
  moved the Hoeffding trees and the rules to Kish's size; the gradient trees were listed among the
  deferred items of the review of 2026-12-12 and the builder was added on 2026-12-19 unchanged.
- **Since:** the newest build only (no builder in 2.2.0 or earlier builds).
- **A better answer:** keep the weighted moments and put Kish's size `n = W^2 / sum(w^2)` (one
  more running sum a leaf and a slot, as the regression tree's observers already carry) in the
  three places: attempt every `grace_period` of `n` gathered, `F = n * mean^2 / var` on
  `(1, n - 1)`, penalty `2 * gamma / n`. The variance of a weighted mean of independent terms is
  `var * sum(w^2) / W^2 = var / n`, so this is the exact form, and at unit weights it is the
  present code to the bit.
- **Checked:** run (newest build), read.
- **The lead's note:** Also filed as [RUL-01](CROSS-CUTTING.md#rul-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-frs-01). At a constant weight of 100 the departure is toward more splitting, which costs on noise and pays where there is structure; the damage at small weights is carried by the schedule, the test and the penalty together. On `main` only, in no release.

<a id="frs-02"></a>
#### FRS-02: `sgt_regressor`'s default `gamma = 1` is in the target's squared unit: a target in small units never splits

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults a target whose sd is 0.01 or less (returns, rates, spreads)
  is served one constant; nothing reports it.
- **Where:** `crates/rheon-core/src/sgt.rs:705`; `python/rheon/_spec_sgt.py:263` (`gamma: float =
  1.0`); the docstring says only "the penalty a split pays, at least 0".
- **What happens:** a split's loss change per row is of the order of the squared difference of the
  two sides' means, in the target's squared unit; the penalty `2 * gamma / W` is added to it as a
  pure number. For a target multiplied by `s` the gain scales as `s^2` and the penalty does not,
  so below about `s = 0.1` on this stream no split can show a negative penalized loss, whatever
  the evidence. The classifier's gradients and Hessians are unit-free, so its `gamma` is not
  affected.
- **Evidence:** `sgt_units.py`, the planted stream with the target multiplied by `s`, unit
  weights, defaults; rmse divided by `s`, second half (best constant 2.0115):

  | `s` | default `gamma = 1` | distinct predictions in the last 5,000 rows | `gamma = s^2` |
  |---|---|---|---|
  | 0.001 | 2.0120 | 1 | 0.4230 |
  | 0.01 | 2.0120 | 1 | 0.4230 |
  | 0.1 | 0.5003 | 6 | 0.4230 |
  | 1 | 0.4230 | 15 | 0.4230 |
  | 10 | 0.4215 | 15 | 0.4230 |
  | 1,000 | 0.4215 | 15 | 0.4230 |

  At `s = 1` the penalty buys nothing measurable: `gamma = 0` gives 0.4215, `gamma = 1` 0.4230,
  `gamma = 10` 0.4526. The other tree regressors are exactly equivariant in the target's unit
  (`units_river_time.py`: 0.3513, 0.3603, 0.2848, 0.5051 at `s = 0.001`, 1 and 1,000 alike).
- **How it got here:** the default is river's, kept when the model was ported (plan entry 619);
  river's own regressor has the same dependence. The repository's regression tree had its
  absolute radius replaced by a learned one after an earlier finding; the same pass was not made
  over the gradient tree's constants.
- **Since:** the newest build only.
- **A better answer:** state the penalty in units of the loss the leaf already measures: multiply
  `gamma` by the target's running variance (the mean squared gradient at the root before its first
  update, which the root's statistics hold), or make the regressor's default `gamma = 0`, since
  the F test at `delta = 1e-7` is already the guard against a split and the measured effect of
  the penalty at unit scale is under 0.4% of rmse.
- **Checked:** run (newest build), read.
- **The lead's note:** Also filed as [DFL-04](CROSS-CUTTING.md#dfl-04) and [ARC-04](CROSS-CUTTING.md#arc-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-frs-02). On `main` only, in no release.

<a id="frs-03"></a>
#### FRS-03: the gradient tree tests "split against doing nothing", not "split against the leaf's own update": a stream with nothing to find is split in every run

- **Kind:** theory
- **Severity:** Medium. At the defaults and unit weights, 8 of 8 null streams grew a false split
  in both the regressor and the classifier; the damage is local (a few rows far off, or many rows
  slightly off). The published algorithm and river do the same.
- **Where:** `crates/rheon-core/src/sgt.rs:1065-1090` (the split is chosen when its penalized mean
  loss change is below the null update's, then one test of that mean against zero).
- **What happens:** a leaf whose prediction is off its target's mean (always true of the root,
  which starts at `init_pred = 0`) has a real, eventually significant loss reduction available
  from the plain Newton update. Every candidate split contains that reduction (both children
  shift toward the mean) plus an in-sample gain from two fitted values instead of one, which over
  the hundred or so candidate cuts (four features, up to 31 cuts each) is of the order of `chi2 / (2 W)` a row and exceeds the penalty
  `2 / W` once the best of the cuts has a chi-square above 4. So the split beats the null update
  on the estimate, and the test that follows passes because of the mean shift, not because the
  two sides differ. Nothing tests the split's gain over the update.
- **Evidence:** `sgt_null2.py`, eight seeds of `y = 0.2 + N(0,1)` and of a label with probability
  0.3, four standard normal features independent of both, 20,000 rows, defaults, unit weights:
  every seed ends with two leaf values in the last 5,000 rows. Regressor, seed 0: 4,997 rows at
  0.199 and 3 rows at 2.372 (11 noise sds from the truth for those rows); seed 4: 4,473 rows at
  0.226 and 527 at 0.035 (0.165 off, 23 standard errors of the mean at 20,000 rows); seed 1: half
  the rows at 0.124. Classifier, seed 0: 30 rows served 0.807 where the truth is 0.3; seed 7: 17
  rows at 0.507. River's `SGTRegressor` on the first four of the same streams reports 2, 1, 1, 1
  splits and no node update (`sgt_null_river.py`). The nominal level of a test is `1e-7`.
- **A better answer:** test what is being decided. Either apply the leaf's Newton update first
  whenever it is significant and only then score cuts on the re-centred gradients, or test the
  per-row difference between the split's loss change and the null update's (its mean and variance
  come from the same slot moments), with the level divided over the cuts scored as the regression
  tree does. The regression tree's own repair of the same defect (its split-against-none test,
  earlier finding TREE-01) is the precedent.
- **Checked:** run (newest build; river for reference), derived.

<a id="frs-04"></a>
#### FRS-04: `leaf_model="ridge"` serves isolated predictions 9 to 87 noise sds from the truth just after a split, at unit weights, in every run

- **Kind:** implementation
- **Severity:** Medium. Not the default leaf, but the documented alternative; 2 to 8 rows in
  20,000 are wild in every seed and they raise the whole-stream rmse above the mean-leaf tree's.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:631-648` (a child starts an empty covariance
  and keeps the parent's slopes as a prior), `:750` (`pen = ridge / w_sum`), `:782-812` (the
  standardized solve divides by the child's own sample sd), `:1077-1083` (the adaptive selector
  serves the model whenever the inherited faded errors favour it). Keywords `leaf_model`,
  `leaf_ridge`, `leaf_standardize`, `leaf_prediction`.
- **What happens:** a child's second to fifth rows solve a ridge on the correlation matrix of two
  to five points in four dimensions. The penalty shrinks the standardized slope, so in raw units
  it is `pen * sd^2` with `sd` the spread of those few rows; where they happen to lie close
  together in one feature the raw slope is unbounded, and the next row, an ordinary distance away,
  is extrapolated along it. The adaptive selector does not protect the child, because it inherits
  the parent's faded errors (which favour the model) and its memory is about 20 rows.
- **Evidence:** `ridge_spike.py`, the planted stream, five seeds, unit weights, everything default
  but the leaf options; the planted function lies in about (-4, 6):

  | seed | default (adaptive, perceptron): rmse all rows, max abs error | adaptive, ridge: rmse all rows, max abs error, rows over 6 | `leaf_ridge = 10` |
  |---|---|---|---|
  | 1 | 0.416, 5.2 | 0.771, 86.8, 6 rows | 0.513, 44.9, 4 rows |
  | 2 | 0.328, 4.1 | 0.467, 36.2, 4 rows | 0.337, 17.9, 3 rows |
  | 3 | 0.408, 5.0 | 0.396, 15.1, 2 rows | 0.370, 8.9, 1 row |
  | 4 | 0.370, 4.8 | 0.381, 9.6, 5 rows | 0.344, 5.0, none |
  | 5 | 0.331, 6.0 | 0.505, 47.9, 8 rows | 0.355, 22.3, 3 rows |

  Seed 1, row 4,129: truth -2.0, the mean leaf would serve -1.40, the ridge leaf serves +84.76;
  the rows before and after are within 0.3. Over the second half the ridge leaf is the better
  model (0.324 against 0.351), which is why the wild rows matter: they are the cost of an option
  that otherwise wins. Under a constant weight the same rows move with the weight (max error 9.9
  at a weight of 0.01, 97 at 100: `leaf_unit.py`), through `pen = ridge / w_sum` ([FRS-05](#frs-05)).
- **Since:** the build of 2026-12-11 (max abs error on seed 1: 1,018.6 there, 17.4 in the build
  of 2026-12-13, 86.8 in 2.2.0 and the newest; `since.py`).
- **A better answer:** shrink toward the parent in the parent's units and count the prior in rows:
  standardize a child's features by the parent's spread until the child has its own (Kish size
  above, say, `2 (k + 1)`), and give the inherited slope a prior weight of a stated number of rows
  rather than `ridge / w_sum` on a matrix of rank one or two; and let the adaptive selector start
  a child on the mean until the child's own errors exist.
- **Checked:** run (newest build and the build of 2026-12-11), read.

<a id="frs-05"></a>
#### FRS-05: inside the leaf models a weight is a step size and a count: every tree regressor, forest and rule set at its defaults changes its predictions when the weights are multiplied by a constant

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. The default path; 16% to 40% more error at a constant weight of 10 or 100
  where the tree itself is unchanged; a runaway to 1e10 with `leaf_standardize=False`.
- **Where:** `crates/rheon-core/src/leaf_linear.rs:511-518` (standardized perceptron: step
  `alpha = ew / (1 + ew * norm2)` with `ew = 2 * learning_rate * w`), `:445` (raw perceptron:
  gradient `2 (pred - y) w`), `:385-386` (`std_of`: needs `w_sum > 1.0` and divides by
  `w_sum - 1.0`), `:750` (ridge: `pen = ridge / w_sum`). Defaults `leaf_prediction="adaptive"`,
  `leaf_model="perceptron"`, `leaf_learning_rate=0.01`, `leaf_ridge=1.0`; the same leaf under
  `hat_regressor`, `arf_regressor`, `amrules` (`pred_*`) and the wrappers.
- **What happens:** the split machinery reads Kish's size, so the tree is the same tree under any
  constant factor. The leaf's learner is not: the perceptron's learning rate is multiplied by the
  weight (a weight of 100 makes it a normalized step of nearly 1, a weight of 0.01 a rate of
  1e-4), its standardization needs more than one unit of weight before a spread exists and
  applies Bessel's correction in weight units (at a weight of 0.01 the first 100 rows of a leaf
  have no spread and the next ones a spread inflated by up to tenfold), and the ridge's penalty is
  one unit of weight rather than one row.
- **Evidence:** `wdecomp.py` and `leaf_unit.py`, the planted stream, error against the planted
  function, newest build. Mean leaves are invariant: `leaf_prediction="mean"` moves by at most
  3.6e-15 across weights from 0.01 to 100 for the plain tree and the adaptive tree. With a leaf
  model:

  | constant weight | default tree, all rows | default tree, first 2,000 rows | `leaf_prediction="model"`, second half | `amrules` default, second half | `arf_regressor` default, second half |
  |---|---|---|---|---|---|
  | 0.01 | 0.525 | 1.129 | 0.521 | 0.653 | 0.316 |
  | 0.1 | 0.476 | 1.022 | 0.342 | 0.520 | 0.284 |
  | 1 | 0.416 | 0.766 | 0.353 | 0.505 | 0.285 |
  | 10 | 0.506 | 0.917 | 0.609 | 0.682 | 0.319 |
  | 100 | 0.514 | 1.073 | 1.021 | 0.710 | 0.327 |

  At a weight of 100 the model leaf alone has an error equal to the noise sd; the adaptive
  selector hides most of it by falling back to the mean, which is why the default loses "only"
  24% over the stream and 40% over its first 2,000 rows. With `leaf_standardize=False` and
  `leaf_prediction="model"` a weight of 100 runs away: rmse 3.0e10 (a weight of 10: 1.37; of 1:
  0.380). Single predictions differ from the unit-weight run by up to 6 noise sds in every case.
- **How it got here:** the leaf was written on 2026-12-08 (plan entry 621) with river's update, in
  which a weight multiplies the gradient. Plan entries 606 and 695 moved the tree's tests to
  Kish's size; the review of 2026-12-12 raised the leaf as the leftover and the plan lists it as
  deferred. Meanwhile the leaf became the default of four models and of the wrappers' members.
- **Since:** the build of 2026-12-11 (default tree, second half, at a weight of 0.01: 1.014
  against 0.337 at 1). In the builds of 2026-12-13 and 2.2.0 the default tree at a weight of 10
  reads 0.386 against 0.321 and 0.407 against 0.351 (`since.py`).
- **A better answer:** read a row's weight over the leaf's running mean weight
  `m = sum(w^2) / sum(w)` (the form the explanation page gives for `glm`): step with `w / m`,
  take the spread as `s / W * n / (n - 1)` with `n` Kish's size and require `n > 1`, and state the
  ridge in pseudo-rows, `pen = ridge * m / w_sum`. At unit weights all three are the present code.
- **Checked:** run (four builds), read.
- **The lead's note:** Also filed as [RUL-01](CROSS-CUTTING.md#rul-01), [ARC-03](CROSS-CUTTING.md#arc-03), [DFL-05](CROSS-CUTTING.md#dfl-05), [DEC-05](CROSS-CUTTING.md#dec-05) and [OUT-11](CROSS-CUTTING.md#out-11); counted once, here. The second run: [confirmed](VERIFICATION.md#v-frs-05).

<a id="frs-06"></a>
#### FRS-06: the Mondrian forests' aggregation step and prior are in the weights' unit: a constant weight of 0.01 nearly doubles the regressor's error

- **Kind:** theory, accumulated decision
- **Severity:** Medium. Every build; at small weights the aggregation barely moves from its prior
  (a mix over all depths), at large weights it collapses onto the deepest leaf.
- **Where:** `crates/rheon-core/src/amf/regressor.rs:285` (`delta = step * w * loss`),
  `crates/rheon-core/src/amf/classifier.rs:232-234` (`(count + dirichlet) / (w_sum + dirichlet *
  C)` on weighted counts, then `step * w * log p`). Defaults `step = 1.0`, `dirichlet = 0.5`.
- **What happens:** the exponential-weights rate of the aggregation is multiplied by the row's
  weight, and the classifier's Dirichlet prior of half an observation is compared with weighted
  counts. The partition does not depend on the weights (with `use_aggregation=False` the output
  is identical to the bit under every constant, `wdecomp.py`), so the whole effect is the
  temperature of the mix.
- **Evidence:** `wscale.py`, planted streams, second half, newest build (the builds of 2026-12-13
  and 2.2.0 give the same regressor numbers; the build of 2026-12-11 shows 1.031 against 0.915):

  | constant weight | `amf_regressor` rmse | `amf_classifier` log loss (Bayes 0.4227) |
  |---|---|---|
  | 0.01 | 1.098 | 0.6704 |
  | 0.1 | 0.694 | 0.5480 |
  | 0.5 | 0.563 | 0.4915 |
  | 1 | 0.593 | 0.4891 |
  | 10 | 0.673 | 0.4994 |
  | 100 | 0.675 (no aggregation: 0.675) | 0.5085 |

- **How it got here:** plan entry 617 ported the algorithm with a weight as a number of copies of
  the row. The regressor's `step_scale="residual"` (added later) made the step free of the
  target's unit by dividing the loss by a running scale; the same care was not taken for the
  weight, and the forests were outside plan entries 606 and 695.
- **Since:** the build of 2026-12-11.
- **A better answer:** the same as [FRS-05](#frs-05): use `w / m` with `m` the running mean weight in the
  aggregation's exponent and in the classifier's counts, so that `step` and `dirichlet` keep
  their meaning (a rate per observation, a prior in observations).
- **Checked:** run (four builds), read.
- **The lead's note:** Also filed as [RUL-01](CROSS-CUTTING.md#rul-01); counted once, here.

<a id="frs-07"></a>
#### FRS-07: under a constant weight that is not a power of two, the adaptive trees, the forests, the rules and the wrappers still take a different path through rounding

- **Kind:** implementation
- **Severity:** Low. A threshold reached one row earlier or later; the effect on error is within
  the spread between seeds, but outputs are not reproducible across a change of weight unit.
- **Where:** not located in the code (the plain trees' schedule has a slack factor for this; the
  callers that feed bootstrap draws or drift windows appear not to).
- **Evidence:** `wscale.py` and `wdecomp.py`: at a weight of 0.5 every model here matches unit
  weights exactly. At 0.1 `hat_classifier` moves a probability by 0.51 (also at 0.01),
  `online_bagging` over the classifier tree by 0.12, `online_boosting` by 0.60 (0.16 at 0.01),
  `arf_regressor` with mean leaves goes from rmse 0.330 to 0.344 and `amrules` with mean rules
  from 0.820 to 0.773; all of these match to 1e-14 at 3, 10 and 100. `arf_classifier` moves a
  probability by 0.10 to 0.13 at every constant tried but 0.5. The plain classifier and regressor
  trees with mean leaves stay within 4e-14 at every constant.
- **Since:** not checked in older builds.
- **A better answer:** apply the plain trees' slack on the Kish schedule wherever a Kish size is
  compared with a threshold (the rules' expansion, the adaptive trees' alternates, the members
  fed by draws).
- **Checked:** run (newest build).

<a id="frs-08"></a>
#### FRS-08: the Mondrian forests draw their cuts in raw feature units: with features in mixed units the default `amf_regressor` is worse than a constant and `amf_classifier` learns nothing

- **Kind:** theory, accumulated decision
- **Severity:** High. Features in different units are the ordinary case; at the defaults the
  regressor's error is above the best constant's in three of three seeds and nothing in the run
  reports it. The builder's docstring does say to put features on comparable scales.
- **Where:** `crates/rheon-core/src/amf.rs:235-245` (`range_extension`: the sum over features of
  the raw distance outside the node's box), `crates/rheon-core/src/amf/regressor.rs:339` (the
  cut's time and feature are drawn from it); the classifier likewise. Builders `amf_regressor`,
  `amf_classifier`; no keyword governs it.
- **What happens:** a Mondrian cut falls on a feature with probability proportional to that
  feature's raw extent. A feature measured in units a thousand times larger takes essentially
  every cut; a feature in small units is never cut, whatever it explains. The forest is exactly
  equivariant under one common factor on all features (0.5930 at 1e-3, 1 and 1e3), so only the
  ratio of units matters.
- **Evidence:** `river_gap.py` and `amf_units.py`, the planted streams with the four features
  multiplied by (1e-3, 1, 1e3, 50); the planted function's regions are on the first feature.
  Second half, defaults:

  | stream | common unit | mixed units | no-feature reference |
  |---|---|---|---|
  | regression, seed 1 (rmse) | 0.593 | 2.179 | 2.012 (best constant) |
  | regression, seed 2 | 0.662 | 2.162 | 1.999 |
  | regression, seed 3 | 0.640 | 2.184 | 2.010 |
  | classification, seed 1 (log loss, Bayes 0.4227) | 0.4891 | 0.6867 | 0.6931 (probability 0.5) |

  The Hoeffding trees, the adaptive forest and the rules on the same mixed-unit stream move by at
  most 11% (`units_river_time.py`).
- **How it got here:** plan entry 617 ported the algorithm, whose analysis assumes features
  scaled to a common box. The regression tree's absolute radius and the half-space trees'
  default limits had the same assumption and were both replaced by learned scales after earlier
  findings (TREE-03, RUN-09); the forests kept theirs with a sentence in the docstring.
- **Since:** the build of 2026-12-11 (regressor 2.002 against 0.915; classifier 0.682 against
  0.547); the same in 2.2.0.
- **A better answer:** divide each feature's extension by a per-feature scale learned from the
  first rows and then frozen (the range or a robust spread, as the half-space trees' learned
  limits now do), with the raw form kept behind a keyword for callers who have scaled their
  features; or refuse or warn when the first rows' ranges differ by more than a stated factor.
- **Checked:** run (builds of 2026-12-11, 2.2.0 and newest), read.
- **The lead's note:** Also filed as [OUT-09](CROSS-CUTTING.md#out-09) and [ARC-06](CROSS-CUTTING.md#arc-06); counted once, here. The second run: [confirmed, smaller](VERIFICATION.md#v-frs-08). The regressor in mixed units is at the constant's error (0.1% to 1% above), not 8% above. The classifier still learns something where the feature that takes the cuts carries signal; "learns nothing" needs the signal wholly on a small-unit feature. Counted Medium (filed High): the builder's docstring states that the features must share a scale, and the second run found the regressor at the error of a constant, not above it, and the classifier still learning a little.

### Earlier findings rechecked (FRS)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| KISH-01 | fixed | run, `old/kish/decay.py`, builds of 2026-12-13 and newest | under growing weights the first split now comes at row 6,250 (unit weights 6,400 to 6,600); the earlier build never split |
| KISH-03 | fixed in part | run, `old/kish/slip.py`, both builds; `wdecomp.py` | the plain trees with mean leaves are free of a constant factor to 2e-15; the adaptive trees, forests, rules and wrappers are not ([FRS-07](#frs-07)), and the leaf model is not ([FRS-05](#frs-05)) |
| KISH-06 | stands | run, `leaf_unit.py` | restated with its mechanism and sizes as [FRS-05](#frs-05) |
| LEAF-01 | fixed | run, `old/leaf/sk_collapse.py`, both builds | intervals are emitted at every level through 200,000 rows on Gaussian and t(3) noise, coverage within 0.01 of nominal; the earlier build emitted none at 0.5 after 1,000 rows |
| SPL-02 | fixed | run, `old/split/reg_robust.py`, both builds | one row at 1,000 in the first grace period: rmse 0.133 with 70 leaves, against 0.44 to 0.68 and a stump before |
| ENS-01 | fixed | run, `old/ens/hst_learned.py`, both builds | one gross value in the first window no longer moves the AUC (0.996 at every size; it fell to 0.50 before) |
| ENS-02 | stands | run, the same script, section C | a feature constant through the first window, then varying: AUC 0.34, 0.92 and 0.50 at the three levels tried with learned limits, 1.000 with given ones |
| TREE-03 | fixed | run, `units_river_time.py` | features multiplied by 1e-3 or by 1e3 give the default regressor rmse 0.316 and 0.335 against 0.351 at unit scale: no coarse tree on small features |
| TREE-01 | not rechecked directly | | the regressor was not run on a null stream here; the same defect is present in the gradient trees ([FRS-03](#frs-03)) |
| ENS-03 | fixed | run, `old/ens/hst_extra.py`, both builds | 20,000 zero-weight rows after the first period now cost 5.1 microseconds a row (358 in the build of 2026-12-13) |
| ENS-08 | worse | run, the same script, both builds | `half_space_trees` with `n_trees=8`, `height=10`, two features (a state 71 bytes under the default cap): the second window's AUC is 0.389 with 25 distinct scores and 92.7% of ordinary rows scoring above 0.99, and later windows 0.941; the build of 2026-12-13 gave 0.992 and 0.998 on the same rows. With `max_state_bytes=4e6` the newest build gives 0.996 and 0.999. The cause was not traced |
| AMF-01, SPL-01, SPL-03, SPL-05, ENS-04, ENS-09, LEAF-08, STC-01 | not rechecked | | AMF-01 was High and stays open here: the effect of raising a full forest's cap was not rerun |

### Checked and found sound (FRS)

- The regression tree's structure under weights: with mean leaves, a constant weight from 0.01 to
  100 leaves `hoeffding_tree_regressor` and `hat_regressor` (with and without bootstrap draws)
  unchanged to 4e-15 (`wdecomp.py`).
- `hoeffding_tree_classifier` at its defaults: free of a constant weight to 4e-14, log loss 0.4304
  against a Bayes 0.4227 on the planted rule (`wscale.py`).
- `half_space_trees` with learned limits: scores free of a constant weight to 2e-15 (`wscale.py`).
- `random_cut_forest` refuses a weight other than 0 or 1 with a message naming the column and the
  row, rather than reading it as a count (`wscale.py`).
- `hoeffding_tree_regressor`, `hat_regressor`, `arf_regressor`, `amrules` and `amf_regressor`
  are exactly equivariant in the target's unit (identical rmse / s at s = 1e-3, 1, 1e3); the
  first four move by at most 11% under features in mixed units (`units_river_time.py`).
- Against river's `HoeffdingTreeRegressor` at its defaults on the same three planted streams
  (second-half rmse against the planted function): the default tree 0.351, 0.210, 0.326, river
  0.246, 0.411, 0.230. Neither dominates; river grows more leaves (61 to 71) and the difference
  between the two is of the size of the difference between seeds (`river_gap.py`).
- Cost at four features and 20,000 rows, process CPU, one run each (not a minimum of five):
  `hoeffding_tree_regressor` 0.9, `sgt_regressor` 0.9, `amrules` 1.7, `hat_regressor` 2.0,
  `arf_regressor` 9.0 and `amf_regressor` 75.9 microseconds a row (river's tree in Python: 96).
  The Mondrian forest is the outlier, 8 times the ten-tree adaptive forest; its cost was not
  broken down.

### Leads not confirmed (FRS)

- `half_space_trees` close to its byte cap lost its second window between the build of 2026-12-13
  and the newest (the ENS-08 row above): which change of the 825 lines added to `hst.rs` since
  did it, and how wide the affected range of `n_trees` and `height` is, was not traced.

- `amf_regressor` at 76 microseconds a row with four features and ten trees: whether this is the
  depth of the trees, the aggregation's upward pass or allocation was not examined.
- The 64 MiB forest cap and `amf_classifier`'s log loss (an outside lead): not checked.
- The ridge leaf solves its system on every learned row (`leaf_linear.rs:738`, a Cholesky of
  order k a row a leaf); the cost at many features was not timed.
- `sgt_*` freeze each feature's bin width at the first attempt, which under [FRS-01](#frs-01) moves with the
  weights' unit; whether the frozen radius is itself sound was not examined.
- Whether `online_bagging` and `online_boosting` multiply the row weight by the draw before a
  member whose leaf or step reads the weight as a count (which would make [FRS-05](#frs-05) apply to every
  member through the draw as well): read not done; the earlier finding KISH-05 says so for the
  adaptive trees.

<a id="area-gar"></a>
## The GARCH family, `dcc`, `deco`, `dist_fit` and `tails` (GAR)

### Coverage (GAR)

Read: `crates/rheon-core/src/garch.rs` (the module documentation in full, the configuration, the
report and reason paths), `garch/fit.rs` (the level, the cuts, `params_se_identified`, `fit`,
the kurtosis and Satterthwaite factors), `garch/series.rs` (`start`, `settle`, `buffer_row`,
`bound`), `garch/decay.rs` (`restarts`, `localized`; the file is new since 2026-12-13), the
`garch` and `dcc` sections of `docs/models/volatility-and-distributions.md`, and the history of
these files (`git log`, `git log -S`). `dcc.rs` was run, and read only for the place of its
gate. `deco.rs`, `dist_fit.rs` and `tails.rs` were not reviewed (`dist_fit.rs` and `tails.rs`
are unchanged since 2026-12-13; `deco.rs` changed by 98 lines that were not read).

Ran, all under the newest build unless a build is named: `g1.py` (defaults against the
library's own explicit starts and two running variances, six streams, ten seeds of 16,384
rows), `gate.py` (an independent re-computation of the start's tests from the `arch` package's
batch fit), `g1b.py` (what a short start costs later), `g1c.py` (an emulated start that tests
the forecast), `g2.py` (a decay), `g3.py` (horizons, persistence near 1, one extreme return,
many targets), `g5.py` (`dcc`), `g6.py` (a session clock), `g7.py` (a late onset, the state
cap), `tm.py` (cost per row), and `since.py` under the builds of 2026-12-11 and 2026-12-13,
the 2.2.0 build and the newest. The loss throughout is QLIKE against the true conditional
variance of the simulated stream, `mean(ŝ/s − ln(ŝ/s) − 1)`: 0 is perfect, and for a small
relative error `δ` in the variance it is `δ²/2`.

Not covered: FIGARCH, GARCH-X inputs, variance targeting, `asymmetric=True` in `dcc`, saved
states, and the three files named above.

### How this area got here (GAR)

`garch` arrived on 2026-11-21 (commit `bda227925`, plan entry 492) as a recursive
quasi-likelihood estimator started from a batch fit of a fixed number of rows. On 2026-11-27
the fixed row floors were removed and the start became a pair of tests on the fit
(`21f1089ec`); the rule the owner set on 2026-11-22, that no row count is a solution to an
early-data problem, names this start as its pattern. On 2026-12-01 one level, 0.001, was set
for every start test (`ea6d26572`), and the same day the default start was given cuts at half
that width (`5e95e035d`), because from a short start the online steps were measured two to
seven times as far from the `arch` package's batch fit at 10,000 and 100,000 rows. On
2026-12-02 the level was spread over the tries and the tries were set at each doubling of the
rows seen, also past the buffer's cap (`690045569`: a level read afresh at every try opened on
a null stream with chance 0.07 by a million rows, and a try at every buffer cost too much). On
2026-12-13 the Gaussian tests were scaled by the fourth moment of the standardized residuals
(`63a4c71f9`, answering the earlier finding VOL-02). On 2026-12-17, after the 2.2.0 tag,
`half_life` was accepted (`a2b42d24a`, plan entry 768): the decayed start uses the explicit
start's cuts whatever the caller gave, because the halved cuts failed 94% of rows at a
half-life of 250, and a running copy of the localization test is read before every report.

Each step answered a measured problem. Their sum is a start that asks whether the
**parameters** are known, to a tolerance set by how far the online recursion later strayed
from a batch fit, on a schedule that grows with the age of the stream, and that reports
nothing until then. The output is not the parameters; it is the variance. Measured in the
variance's own loss, the forecasts the start withholds are five to sixty times better than the
running variances a user would fall back on ([GAR-01](#gar-01)); the halved cuts change nothing
measurable in the forecast after row 8,192 ([GAR-01](#gar-01)); a series with no ARCH effect, whose right
forecast is its mean square, is never given one ([GAR-02](#gar-02)); a GARCH effect that begins at row
20,000 is first served at row 32,768 ([GAR-03](#gar-03)); the same pattern withholds every correlation of
a constant-correlation panel in `dcc` ([GAR-04](#gar-04)); a spec's shared state cap turns the 2,048-row
wait into "never" at sixteen targets ([GAR-05](#gar-05)); and the repair of 2026-12-13 doubled the wait
on real heavy-tailed GARCH ([GAR-06](#gar-06)). What the start does serve is sound: once started, the
variance, the horizons, the decayed fit and `dcc`'s parameters all agree with independent
references (see "Checked and found sound"). The area's defect is in what is withheld, not in
what is computed.

There are now three sets of cuts for the same decision: the default's (halved), an explicit
`warm_rows`' (full width), and a decayed start's (full width whether or not `warm_rows` is
given, `garch.rs:599-601`). So `garch(half_life=4000)`, nearly no decay at all on a
16,384-row stream, first serves at rows 256 to 1,024 where the plain default first serves at
2,048 to 4,096 (`g2.py`). The three paths differ by what their histories were measured
against, not by a principle.

### Findings (GAR)

<a id="gar-01"></a>
#### GAR-01: The default start withholds the variance until omega, alpha and 1 − P are each known to a relative standard error of 0.39, 0.21 and 0.51; that takes 2,048 to 8,192 rows of a textbook GARCH(1,1) and past 16,384 at persistence 0.999, the forecasts withheld are 5 to 60 times better than a running variance, and the tighter cuts buy nothing measurable later

- **Kind:** accumulated decision, theory
- **Severity:** High. At the defaults, on the streams the model is for, 14% to 33% of a 16,384-row stream reads null (85% on a weakly clustering series, every row at persistence 0.999 in four seeds of five), while a forecast far better than the alternatives is in hand.
- **Where:** `crates/rheon-core/src/garch/fit.rs:803-807` (the default's cuts: half of `PARAM_SE_CUT`, `OMEGA_REL_SE_CUT` and `FEEDBACK_REL_SE_CUT`, and `1/Φ⁻¹(0.975)` on `1 − P`), `fit.rs:927-1147` (`params_se_identified`), `crates/rheon-core/src/garch/series.rs:416` (a fit that fails it waits as `not_identified`), `crates/rheon-core/src/garch.rs:155-161` (the reason given), `garch.rs:599-601` (which starts use which cuts). Defaults: no keyword but the target.
- **What happens:** A try's fit is served only if the likelihood-ratio test rejects constant variance and every parameter passes a standard-error cut. For the default start of `garch` those are `SE(α), SE(β) ≤ 0.076`, `SE(ω)/ω ≤ 0.39`, `SE(α)/α ≤ 0.215` and `SE(P)/(1 − P) ≤ 0.51`. `gate.py` recomputes each from the `arch` package's batch fit of the first `n` rows and the expected information by the sensitivity recursion; its first passing doubling equals the library's first served row on 20 seeds of 20, so the mechanism is the one stated. The likelihood-ratio test and the two absolute cuts are passed early (at 512 rows the test passes on 8 seeds of 10 and no seed fails `SE(α)` or `SE(β)`). What binds are the three **relative** cuts: at 1,024 rows all ten seeds still fail `SE(ω)/ω` and `SE(α)/α` and eight fail `1 − P`. These are statements about the parameters. `ω` and `1 − P` are the two a GARCH identifies worst, they are nearly collinear in the likelihood (the long-run level is `ω/(1 − P)`), and the one-step variance barely depends on which of them is right. The relative cut on `1 − P` also tightens without limit as the persistence approaches 1, which is where volatility series live. The forecast's own uncertainty is a different and much smaller quantity: by the delta method `Var(ln ŝ_t) = d_tᵀ C d_t` with `d_t = ∂ln s_t/∂θ` and `C = c_z H⁻¹/n`, whose mean over rows is `2 c_z k/n` because `H` is half the mean of `d dᵀ`. At the 2,048 rows where the default start opens, that is a variance forecast known to about 6% (one standard error): the start waits for a precision no reader of a variance forecast asked for.
- **Evidence:** `g1.py`, ten seeds of 16,384 rows a stream, the newest build, defaults against the library's own explicit start (`warm_rows=500`, the same code under the full-width cuts) and two running variances computed before each row (the mean square so far, and an exponentially weighted mean square with factor 0.94).

  | stream (ω / α / β, shocks) | default: first served row | default: rows withheld | `warm_rows=500`: first served | withheld |
  |---|---|---|---|---|
  | .05 / .08 / .90, normal | 2,048 (9 seeds), 4,096 | 13.8% | 500 (4), 1,000 (6) | 4.9% |
  | .02 / .03 / .95, normal | 4,096 (7), 8,192 (3) | 32.5% | 1,000 (1), 2,000 (9) | 11.6% |
  | .05 / .10 / .85, Student t(5) | 4,096 (8), 8,192 (2) | 30.0% | 500 to 4,000 | 9.5% |
  | .25 / .05 / .70, normal (weak) | never (7), 8,192 (3) | 85.0% | 2,000 to 8,000 | 33.0% |

  Persistence near 1 (`g3.py`, three seeds of 32,768 rows): at `P = 0.995` the default first serves at 4,096, 4,096 and 16,384; at `P = 0.999` at 16,384, never, never; at `P = 0.9998` at 16,384, 16,384, never. `warm_rows=500` serves all nine from rows 1,000 to 4,000 at QLIKE 0.0003 to 0.0006. (`since.py`: at `P = 0.999` four seeds of five never start in 16,384 rows, in every build.)

  What the withheld rows would have been worth, QLIKE against the true variance over the window, the library's own short start against the alternatives (`g1.py`; in brackets the share of the window the short start served):

  | stream, rows | `warm_rows=500` | EWMA 0.94 | mean square so far | default |
  |---|---|---|---|---|
  | .05/.08/.90, rows 1,000-2,048 | 0.0025 (1.00) | 0.0135 | 0.149 | null |
  | .02/.03/.95, rows 2,048-4,096 | 0.0011 (1.00) | 0.0138 | 0.0211 | null |
  | .05/.10/.85 t(5), rows 1,000-2,048 | 0.0064 (0.61) | 0.0431 | 0.154 | null |
  | .25/.05/.70, rows 4,096-8,192 | 0.0006 (0.62) | 0.0254 | 0.0050 | null |

  What the tighter cuts buy later (`g1b.py`, the same ten seeds; default against `warm_rows=250`). On the normal stream at row 16,384 the parameters' distance from the `arch` package's full-sample fit, in its robust standard errors, has medians (0.04, 0.11, 0.11) for (ω, α, β) from the default start and (0.16, 0.11, 0.16) from the short one: the short start is further in `ω`, and both are under a fifth of a standard error. In the output, QLIKE over rows 8,192 to 16,384 is 0.00040 against 0.00038, a paired difference of −0.00002 ± 0.00002: none. On the t(5) stream 0.00088 against 0.00110, +0.0002 ± 0.0002, beside 0.042 for the EWMA. The measurement that set the halved cuts was taken in the parameters; in the forecast the effect is not there.

  A start that tests the forecast (`g1c.py`, emulated outside the library: the `arch` batch fit of the first `n` rows filtered forward over rows `[n, 2n)` with no further learning, against the loss the fit predicts for itself, `½ mean d_tᵀ C d_t` with the pseudo-inverse of the unit-diagonal `H`; ten seeds, means):

  | fitted on the first | .05/.08/.90: realized | predicted | i.i.d. normal: realized | predicted | EWMA 0.94 (first stream) |
  |---|---|---|---|---|---|
  | 128 | 0.170 | 2.94 | 0.059 | 0.98 | 0.009 |
  | 256 | 0.088 | 0.49 | 0.0029 | 0.019 | 0.009 |
  | 512 | 0.0109 | 0.0146 | 0.0009 | 0.0057 | 0.012 |
  | 1,024 | 0.0042 | 0.0039 | 0.0022 | 0.0041 | 0.014 |
  | 2,048 | 0.0014 | 0.0016 | 0.0011 | 0.0012 | 0.011 |
  | 4,096 | 0.0007 | 0.0008 | 0.0005 | 0.0006 | 0.011 |

  From 512 rows the fit's own predicted loss is within about 30% of the realized loss where it is below it and above it otherwise, on all six streams (the other four are in `g1c.b5.out`), and it is far above the realized loss where the fit is bad (128 and 256 rows), so a cut on it errs on the safe side. It needs no identified `β`: on i.i.d. returns, where `β` is not identified at all, the predicted and realized losses are both small.
- **How it got here:** 2026-11-27, the row floors replaced by tests of the fit (`21f1089ec`); 2026-12-01, one level for every test (`ea6d26572`) and, the same day, the default's cuts halved because the online estimate from a short start sat two to seven times as far from the batch fit (`5e95e035d`): a weakness of the recursion answered by a longer wait; 2026-12-13, the kurtosis factor multiplied into the same standard errors (`63a4c71f9`); 2026-12-17, the decayed start exempted from the halved cuts because they failed 94% of rows at a half-life of 250 (`a2b42d24a`). No step measured the forecast.
- **Since:** every build (`since.py`: the builds of 2026-12-11 and 2026-12-13, the 2.2.0 build and the newest give 2,048, and 4,096 to 8,192, on the first two streams).
- **A better answer:** Test the output. (1) Serve a try's fit when it is at its optimum and its own predicted loss, `½ d_tᵀ C d_t` for the row at hand (or its mean over the buffer, `c_z · rank(H)/n` at Kish's count), is under a stated tolerance; with the pseudo-inverse an unidentified direction costs nothing, so the likelihood-ratio test is not needed for the variance. A tolerance of 0.0125 (a variance known to about 16%, the loss of the EWMA the user would otherwise run) serves from 512 to 1,024 rows on these streams. This is a condition on the fit's information and the tails, in the forecast's unit, not a count of rows. (2) Keep the present localization tests for what they are about: whether `coef` is reported, and whether the fit hands off to the online steps. Until the handoff, keep the buffer (it exists today for exactly as long) and refit at each try, serving from the latest fit; that also removes the reason for the halved cuts, which was the recursion's slow recovery from a short start. (3) Emit the forecast's standard error (`√(d_tᵀ C d_t)`, in log variance) as a field, so a caller can gate at its own tolerance. Until then, documenting `warm_rows=500` as the practical setting would help: it is the same estimator and, after row 8,192, the same forecast.
- **Checked:** run (the newest build; the first served rows also under the builds of 2026-12-11, 2026-12-13 and 2.2.0), derived (the mean of `d_tᵀ C d_t`), read (`fit.rs`, `series.rs`)
- **The lead's note:** Also filed as [OUT-03](CROSS-CUTTING.md#out-03) and [DEC-01](CROSS-CUTTING.md#dec-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gar-01). The withheld share is about 12% to 42%, not 14% to 33%. "5 to 60 times better than a running variance" holds for the library's own fit under `warm_rows=500` (4.8 to 15 times against the EWMA); an independent `arch` refit from row 500 is 1.2 to 4.7 times better than the EWMA and worse than it at a persistence of 0.999. So the case for an earlier start is sound, the case for serving any fit from 500 rows is not, and a gate on the forecast is what would separate the two. The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: a GARCH(1,1) with 0.05, 0.08 and 0.90 is first served at row 4,096, 2,048 and 2,048 in three seeds of 16,384 rows, and once served is within 0.0002 to 0.0008 QLIKE of the true variance; identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="gar-02"></a>
#### GAR-02: A series with no ARCH effect is never given a variance: every row of i.i.d. returns reads `not_identified`, at the defaults and with an explicit `warm_rows`, though the model the test accepts has a forecast

- **Kind:** theory, accumulated decision
- **Severity:** High. An output withheld for the whole stream at the defaults; in a panel of targets, the quiet ones (a pegged rate, a thin instrument, residuals already standardized) get nothing.
- **Where:** `crates/rheon-core/src/garch/series.rs:402-409` (a fit whose likelihood ratio is under the cut waits), `crates/rheon-core/src/garch/fit.rs:1153` (`identified`), `crates/rheon-core/src/garch.rs:1237-1238` (`not_identified`), `garch.rs:112-115` ("with no conditional variance to find ... the fit is noise").
- **What happens:** The start's first test is of the hypothesis of constant variance at level 0.001 over all tries. When the test does not reject, the start waits, for good on a stream that is what the hypothesis says. But not rejecting constant variance is a finding with a forecast attached: the mean square. And the reasoning in the module documentation, that the fit is noise because `β` is not identified once `α` is 0, is about the parameters; on that ridge every `(ω, β)` with the same `ω/(1 − β)` gives the same variance, so the forecast is identified where `β` is not.
- **Evidence:** `g1.py`: i.i.d. standard normal returns and i.i.d. Student t(5) returns, ten seeds of 16,384 rows each: 100% of rows withheld under the default, `dist="t"`, and `warm_rows` of 250, 500 and 1,000 (reasons: `not_identified` on 94% to 99.6% of rows, `below_warm_rows` on the rest). On the same rows the mean square so far has QLIKE 0.0009 (rows 500 to 1,000) falling to 0.0001 (rows 8,192 on) for normal returns. `g1c.py`: the unrestricted GARCH(1,1) batch fit on those i.i.d. normal streams, the one the start calls noise, forecasts at QLIKE 0.0009 to 0.0022 when fitted on 512 to 2,048 rows and 0.0003 on 8,192 (table under [GAR-01](#gar-01)): the unidentified fit is a good forecast. `bank.coef()` already returns a withheld fit's parameters while every `var` is null (`g3.py`, the third seed at persistence 0.9998: `coef` 0.0002, 0.037, 0.963 beside the truth 0.0002, 0.04, 0.9598, no row served), so the library holds the forecast it does not report.
- **How it got here:** The identification test was written (2026-11-27) to stop a start on a null stream from handing noise parameters to the online steps, and tightened on 2026-12-02 so that the chance a null stream ever starts stays near 0.001. Both are about the handoff of parameters. That the same test also decides whether a variance is reported was never a decision of its own. The row-count rule of 2026-11-22 then took this start as the pattern for others; `dcc` has it ([GAR-04](#gar-04)), and plan entry 752 proposes starts of the same family (tries at doublings, tests at a spent level) for two more models.
- **Since:** every build (`since.py`).
- **A better answer:** When the test does not reject constant variance, report the constant-variance forecast (the weighted mean square, or the fit's own `s_t`, which on the ridge is the same number) and say so in a field of its own rather than in `withheld_reason`: the series has a variance, it has no dynamics yet. `coef` may stay null, or read `α = 0`. Under the forecast test of [GAR-01](#gar-01) this case needs no special handling: an unidentified direction that does not move the forecast costs nothing.
- **Checked:** run (the newest build; the first served row also under the three older builds named), read (`series.rs`, `garch.rs`)
- **The lead's note:** Also filed as [DEC-01](CROSS-CUTTING.md#dec-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gar-02). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: i.i.d. normal returns are withheld on all 16,384 rows in three seeds of three (64 rows `below_warm_rows`, 16,320 `not_identified`); identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="gar-03"></a>
#### GAR-03: A start is tried only when the rows seen have doubled, so the wait grows with the age of the stream: a GARCH effect that begins at row 20,000 is first served at row 32,768, one that begins at row 40,000 at row 65,536

- **Kind:** accumulated decision, implementation
- **Severity:** High. A row count decides the first served row, at the defaults and with an explicit `warm_rows`; the rows withheld after the evidence is there are bounded only by the rows the stream had already seen.
- **Where:** `crates/rheon-core/src/garch/series.rs:384-390` (`tried` is the rows buffered and dropped in all, `since` reset) and `:507-510` (a try is due when `since >= tried`); `crates/rheon-core/src/garch.rs:182-186`.
- **What happens:** After a try that does not start, the next comes once as many new rows have arrived as had arrived in all, also past the buffer's cap, where the buffer slides. The tries are therefore at rows 64, 128, ..., 16,384, 32,768, 65,536 of the stream whatever the rows say. Two effects. Early: a series whose tests would first pass at 1,536 to 1,920 rows is served at 2,048, and one that would pass at 3,200 to 6,272 at 4,096 or 8,192. Late: the gap between tries is the age of the stream, so evidence that arrives late waits longest. The schedule was adopted on 2026-12-02 for two sound reasons (the cost of a try, and the spending of the test's level over tries), but it makes the first served row a function of the row index, which is what the rule of 2026-11-22 set out to end.
- **Evidence:** `g7.py`, three seeds: i.i.d. normal returns for the first `K` rows, then a GARCH(1,1) (ω .05, α .08, β .90) of the same unconditional variance; a GARCH of these parameters from row 0 starts at 2,048.

  | the GARCH effect begins at row | default: first served row | rows withheld after the onset | `warm_rows=500`: first served |
  |---|---|---|---|
  | 3,000 | 4,096 | 1,096 | 4,000 |
  | 9,000 | 16,384 | 7,384 | 16,000 |
  | 20,000 | 32,768 | 12,768 | 32,000 |
  | 40,000 | 65,536 | 25,536 | 64,000 |

  (All three seeds give the same row in every cell.) Early effect, `gate.py`: scanning `n` every 128 rows for the first at which every default cut passes (the likelihood-ratio cut held at its sixth try's value, so approximate), the ten seeds of the first stream pass at 1,536 to 2,688 rows and are served at 2,048 (nine) and 4,096 (one), a mean of 490 rows later; the second stream passes at 3,200 to 6,272 and is served at 4,096 or 8,192, a mean of 1,050 rows later.
- **How it got here:** 2026-11-27: tries at each doubling of the buffer. 2026-12-02 (`690045569`): a buffer at its cap was being tried once a buffer; to bound the cost of a stream that never starts and to spend the level over a countable sequence of tries, tries were moved to each doubling of the rows seen. The level spent at try `j` is `0.001/(j(j+1))`, which needs the tries to be countable, not to sit at doublings of the stream's age.
- **Since:** not checked in the older builds; the code is of 2026-12-02 and is unchanged since 2026-12-13.
- **A better answer:** Decide a try from evidence, not from the index. A cheap running statistic can say when a full try is worth its cost: the score test of constant variance (the weighted autocovariance of `e²` at a few lags, an `O(1)` update on the buffer's sums), or the change in the buffer's mean log-likelihood at the last try's parameters; a full fit runs when that statistic crosses its own spent level, with a geometric schedule in the rows since the buffer last changed materially as a backstop. Past the cap, where the buffer slides, a try every fixed fraction of the buffer (a quarter, say) costs an amortized constant per row. The level can be spent over tries however they are spaced.
- **Checked:** run (the newest build), read (`series.rs`)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-gar-03). Needs a series that starts quiet. Past 16,372 rows the buffer slides, so the tries are rolling fits and the defect is only their spacing. In the released 2.2.0.

<a id="gar-04"></a>
#### GAR-04: `dcc` withholds every correlation of a panel whose correlations are constant, and 14% to 27% of a true DCC stream, under the same test of parameters

- **Kind:** theory, accumulated decision
- **Severity:** High. The same class as [GAR-02](#gar-02), at the defaults: a constant-correlation panel is the model's own null and a common case; its sample correlation is within 0.03 of the truth while `corr_*` is null for the whole stream.
- **Where:** `crates/rheon-core/src/dcc.rs:1094` (`start`) and `:1353` (`not_identified`); the gate as documented in `docs/models/volatility-and-distributions.md` ("Identification gate", items 2 and 3). `dcc.rs` was run, not traced line by line. Defaults: `half_life="inf"` (a decay is required), nothing else.
- **What happens:** The correlation stage opens only when a likelihood-ratio test rejects constant correlation and `α`, `β` are localized by sandwich standard errors. On constant correlations it never opens. The quantity withheld is `R_t`; under the null it is the normalized target `Q̄`, which the model has been accumulating since the margins opened.
- **Evidence:** `g5.py`, three series with GARCH(1,1) margins, 16,384 rows, four seeds each.

  | panel | first variance row | first correlation row | correlation rows withheld | RMSE of `corr_y0_y1` on served rows | alternatives on rows 50 on |
  |---|---|---|---|---|---|
  | true DCC, α .04, β .94 | 2,048 (3 seeds), 4,096 | 2,304 to 4,352 | 14.1% to 26.6% | 0.006 to 0.013 | EWMA (0.99) 0.070 to 0.080; sample correlation so far 0.102 to 0.105 |
  | constant correlation | 2,048 (3), 4,096 | never | 100% | none served | EWMA (0.99) 0.039 to 0.047; sample correlation so far 0.025 to 0.031 |

  On the true DCC the served correlations are five to thirteen times closer to the truth than the alternatives, so the rows withheld before the start (the correlation stage also waits for every margin's own start, [GAR-01](#gar-01)) are costly ones. With `margins="none"` on pre-standardized data the correlation opens at rows 256 to 512.
- **How it got here:** By its documentation `dcc` has `garch`'s start: the level, the doubling tries, and default cuts tightened on the same measurement ("plain cuts on default starts left online estimates 2× to 7× farther from full-sample fits").
- **Since:** run here only under the newest build.
- **A better answer:** As [GAR-02](#gar-02): where the test does not reject constant correlation, report the normalized target (the constant-conditional-correlation estimate), flagged as such, and keep the test for the handoff of `α` and `β`. And let a margin that has not passed its localization still standardize (by its withheld fit or its running mean square), so that the correlation stage does not inherit the margins' wait.
- **Checked:** run (the newest build)
- **The lead's note:** Also filed as [DEC-01](CROSS-CUTTING.md#dec-01) and [OUT-04](CROSS-CUTTING.md#out-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gar-04). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_more.py`: three GARCH(1,1) series with a constant correlation of 0.5 give a null correlation on all 16,384 rows in two seeds of two (16,256 `not_identified`), while the running sample correlation of the same rows is 0.478 and 0.466; identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="gar-05"></a>
#### GAR-05: The start buffers of a spec's targets share one state cap, so of sixteen true GARCH(1,1) targets in one spec fifteen never start, reported as `not_identified`

- **Kind:** accumulated decision
- **Severity:** Medium. A plausible configuration (a panel as targets of one spec) gets no output for a reason the report does not name; raising `max_state_bytes` cures it.
- **Where:** `crates/rheon-core/src/garch/series.rs:893-902` (`bound`: the cap less 16 bytes, divided by the targets); `crates/rheon-core/src/garch.rs:1237-1238` (the reason).
- **What happens:** The default 256 KB holds 16,372 buffered rows for one target and 1,023 each for sixteen. The default cuts need about 2,048 rows on a textbook process ([GAR-01](#gar-01)), so each buffer slides at 1,023 rows for good and every try fails. The reason is `not_identified`; the cap is not mentioned.
- **Evidence:** `g3.py` and `g7.py`: `T` independent GARCH(1,1) series (ω .05, α .08, β .90), 12,000 rows, one spec with `T` targets.

  | targets | `max_state_bytes` | started | first served rows |
  |---|---|---|---|
  | 1 | default | 1 of 1 | 2,048 |
  | 4 | default | 4 of 4 | 2,048, 2,048, 4,096, 4,096 |
  | 8 | default | 8 of 8 | 2,048 (seven), 4,096 |
  | 16 | default | 1 of 16 | 1,024; the rest never |
  | 16 | 1 MiB | 16 of 16 | 1,024 to 4,096 |
- **How it got here:** The bounded-state rule gives a spec one byte cap per group; the start's wait grew to about 2,048 rows on 2026-12-01; the two were not run together.
- **Since:** not checked in older builds.
- **A better answer:** Size the default cap per target, or let it scale with the number of targets; in any case report a buffer at its cap by its own reason (the one `gmm` and `sarima` use), so the caller learns that `max_state_bytes` is the setting to raise. Under [GAR-01](#gar-01)'s start the buffer needed is a quarter of today's.
- **Checked:** run (the newest build), read (`series.rs`)
- **The lead's note:** Also filed as [DEC-04](CROSS-CUTTING.md#dec-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-gar-05). At ten to twelve targets the damage is partial and looks like slow starts. The reason column is one per spec, so it reads `not_identified` while any target waits and cannot say which. Counted High (filed Medium): the second run: at the defaults a dozen or more series in one spec get no variance at any stream length, and the reason reported points away from the one setting that cures it (`max_state_bytes`, or `warm_rows=500`). In the released 2.2.0.

<a id="gar-06"></a>
#### GAR-06: The repair of the Gaussian start under heavy tails doubled the wait on real GARCH with Student t(5) shocks, and one extreme return in a Gaussian GARCH still moves the first served row from 2,048 to between 4,096 and 16,384

- **Kind:** accumulated decision
- **Severity:** Medium. Realistic returns are heavy-tailed and `dist="normal"` is the default; the cost of the repair landed on the series that do have a process.
- **Where:** `crates/rheon-core/src/garch/fit.rs:223-240` (`qml_kurtosis_scale`: `max(1, (κ̂_z − 1)/2)`, a raw fourth moment with no bound above) and `:947-951` (it divides the information the cuts read).
- **What happens:** The earlier finding VOL-02 (i.i.d. heavy-tailed returns passed the Gaussian start too often) was answered on 2026-12-13 by multiplying every Gaussian standard error by `√c_z` and dividing the likelihood ratio by at least `c_z`. That holds the level on a null stream (ten seeds of i.i.d. t(5), 16,384 rows: none starts, `g1.py`). It also multiplies the rows a true process needs by `c_z`, and by about `z⁴/n` after a single extreme return, as the documentation now says. Combined with the relative cuts of [GAR-01](#gar-01) and the doubling of [GAR-03](#gar-03), the wait doubles or quadruples.
- **Evidence:** `since.py`, GARCH(1,1) (ω .05, α .10, β .85) with t(5) shocks, seeds 100 to 104, default: first served rows 2,048, 2,048, 4,096, 2,048, 2,048 in the build of 2026-12-11 and 4,096, 8,192, 4,096, 4,096, 8,192 in the build of 2026-12-13, the 2.2.0 build and the newest. `g1.py`, ten seeds: 30.0% of rows withheld at the default against 16.2% with `dist="t"`. `g3.py`, a Gaussian GARCH (.05/.08/.90) of 32,768 rows with one return of 15 unconditional standard deviations at row 300, four seeds: first served at 16,384, 4,096, 8,192, 8,192 (clean: 4,096, 2,048, 2,048, 2,048); `dist="t"` serves all four at 2,048.
- **How it got here:** 2026-12-11, VOL-02 found; 2026-12-13, the kurtosis and Satterthwaite factors (`63a4c71f9`); the single-return case was filed the same week (RVL-04) and answered by a paragraph of documentation advising `dist="t"`.
- **Since:** the build of 2026-12-13.
- **A better answer:** The factor is needed for the level of the test, not for the precision of the forecast: under [GAR-01](#gar-01)'s start the forecast's predicted loss carries `c_z` once, where it belongs. Short of that: bound the factor's fourth moment (winsorize `z²` at a high quantile of the buffer, as variance targeting already clips its score), or use the t likelihood for the start's tests when the buffer's kurtosis is past a threshold.
- **Checked:** run (the four builds named)

<a id="gar-07"></a>
#### GAR-07: A series that never starts costs 13 times a started one per row, and 200 to 400 times with `dist="t"` or `"skewt"`

- **Kind:** performance
- **Severity:** Low to Medium. The earlier finding RUN-06 stands; with [GAR-02](#gar-02), a quiet series in a panel is both the one with no output and the expensive one.
- **Where:** `crates/rheon-core/src/garch/series.rs:319-366` (each try: a grid of starting points, projected Newton to rounding, passes over the whole buffer), `crates/rheon-core/src/garch/fit.rs:1389` (`start_shapes` multiplies the grid for a t).
- **What happens:** Tries come at each doubling, each a few hundred likelihood evaluations over the buffer, so the amortized cost per row is a constant, but a large one, and the t's and skewed t's grids and constant-variance fits multiply it.
- **Evidence:** `tm.py`, 16,384 rows, process CPU time on one thread, minimum of five, the newest build, microseconds a row:

  | setting | GARCH stream (starts at 2,048) | i.i.d. normal (never starts) |
  |---|---|---|
  | default | 1.15 | 14.9 |
  | `dist="t"` | 23.9 | 234 |
  | `dist="skewt"` | 57.2 | 459 |
  | `vol="gjr"` | 2.7 | 26.6 |
  | `vol="egarch"` | 3.5 | 40.1 |
  | `half_life=1000` | 1.7 | 18.8 |

  The started default's 1.15 µs a row (2.7 with four horizons to 250 rows) is what the method needs.
- **Since:** RUN-06 was filed against the build of 2026-12-11; not re-timed in older builds here.
- **A better answer:** Warm-start each try from the last try's optimum (one Newton run, not a grid), and skip the full fit while a cheap running score statistic says nothing has changed ([GAR-03](#gar-03)).
- **Checked:** run (the newest build)

<a id="gar-08"></a>
#### GAR-08: Under a decay the running identification test withholds the variance on a test of the parameters, so the column flips between served and withheld hundreds of times at a half-life of 250; after the first served row 0.7% to 0.9% of rows are withheld at half-lives of 1,000 to 4,000, where the documentation says under 0.1%

- **Kind:** accumulated decision, implementation (documentation)
- **Severity:** Low to Medium. New, unreleased code (after the 2.2.0 tag). The served numbers are good; the holes in the column are the cost.
- **Where:** `crates/rheon-core/src/garch/decay.rs:202-337` (`localized`, read before each report), `crates/rheon-core/src/garch.rs:243-247`; `docs/models/volatility-and-distributions.md`, "The running identification gate".
- **What happens:** A decayed fit's parameters are re-tested on every row at Kish's count of the decayed weights; a row that fails is withheld while the filter and the steps go on. The variance of a withheld row comes from the same filter and the same parameters as its served neighbours, one step apart.
- **Evidence:** `g2.py` and `g1b.py`, GARCH(1,1) (.05/.08/.90), five seeds of 16,384 rows:

  | `half_life` (rows) | rows withheld | first served row | served-to-withheld flips a seed | withheld after the first served row | QLIKE of served rows | EWMA 0.94, same rows |
  |---|---|---|---|---|---|---|
  | 100 | 92.1% | 1,024 (one seed), never (four) | 592 | not computed | 0.0100 | 0.0118 |
  | 250 | 16.7% | 256 to 2,048 | 210 to 312 | not computed | 0.0036 | 0.0112 |
  | 500 | 5.7% | 256 to 1,024 | 32 to 62 | 1.69% | 0.0022 | 0.0119 |
  | 1,000 | 4.9% | 256 to 1,024 | 2 to 36 | 0.90% | 0.0014 | 0.0120 |
  | 2,000 | 4.7% | 256 to 1,024 | 0 to 28 | 0.70% | 0.0010 | 0.0120 |
  | 4,000 | 4.7% | 256 to 1,024 | 0 to 36 | 0.66% | 0.0009 | 0.0120 |

  After row 4,096 the withheld share is 0.97% at a half-life of 500, 0.17% at 1,000 and none from 2,000, so the documented "under 0.1% from 1,000" describes the steady state and not the first few thousand rows after a start that opened under the full-width cuts at 256 to 1,024 rows.
- **How it got here:** The decay of 2026-12-17 reused the start's localization test as a per-row test because a decayed fit's evidence can shrink; the test it reused is the one [GAR-01](#gar-01) describes.
- **Since:** the newest build only (the 2.2.0 build refuses `half_life` for `garch`).
- **A better answer:** As [GAR-01](#gar-01): gate the report on the forecast's own standard error at Kish's count (which under a decay is the honest statement that a half-life of 100 rows cannot hold a GARCH forecast to a tight tolerance), and keep the parameters' test for `coef`. Correct the flicker figures or say they are steady-state.
- **Checked:** run (the newest build), read (`decay.rs`)

### Earlier findings rechecked (GAR)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| VOL-02 | fixed | run (`g1.py`) | No default or explicit start on i.i.d. t(5) or normal returns in ten seeds of 16,384 rows each. The repair's cost is [GAR-06](#gar-06). |
| VOL-04 | stands | read | `series.rs:677-686` and `:727-771`: the step and its projection still build several `Vec`s a row. The started default costs 1.15 µs a row (`tm.py`), so the effect is small in absolute terms. |
| VOL-05 | not checked | | Outside the files read here. |
| VOL-06 | stands, by design | run (`g5.py`) | Documented on 2026-12-13 as Engle's targeting. With `margins="none"` on a true DCC (.04, .94) of 8,192 rows the online `(α, β)` are (0.0422, 0.9370), (0.0386, 0.9424), (0.0387, 0.9468) against a two-step batch fit's (0.0417, 0.9379), (0.0392, 0.9394), (0.0382, 0.9467). |
| RUN-06 | stands | run (`tm.py`) | 234 µs a row for `dist="t"` on a series that never starts, against 14.9 for the normal and 1.15 for a started normal; see [GAR-07](#gar-07). |
| RVL-04 | stands (now documented) | run (`g3.py`) | One return of 15 standard deviations moves the Gaussian default's first served row from 2,048-4,096 to 4,096-16,384; see [GAR-06](#gar-06). |

### Checked and found sound (GAR)

- The start's mechanism is as documented: an independent re-computation of the likelihood-ratio test and the five cuts from the `arch` package's batch fit reproduces the library's first served row on 20 seeds of 20 (`gate.py`).
- Once started, the default variance is close to the truth: QLIKE 0.0011 over rows 2,048 to 4,096, 0.0005 over 4,096 to 8,192 and 0.0004 beyond on the textbook stream, against 0.011 for an EWMA and 0.12 to 0.15 for the mean square so far (`g1.py`); end-of-stream parameters within 0.04 to 0.11 of a robust standard error of the `arch` package's full-sample fit, median over ten seeds (`g1b.py`).
- Horizons: `var_h<h>` and `var_sum_h<h>` for `garch` and `gjr` equal the closed form `f_h = ω + P f_{h−1}` at the end-of-stream parameters to a ratio between 1.00002 (h = 2) and 1.0007 (h = 250), the gap being the last row's own step; against the `arch` package's analytic forecast from its own batch fit, 9.216 against 9.236 at h = 1 and 166.54 against 167.07 for the 20-row sum; EGARCH's closed form agrees with a 200,000-path Monte Carlo of its recursion at the library's parameters within 0.7, 0.6 and 1.2 Monte Carlo standard errors at h = 2, 5 and 20 (`g3.py`).
- A decay follows a changed process: after a break at row 8,192 (ω .05 to .20, α .08 to .15, β .90 to .75) QLIKE over rows 9,000 on is 0.0032 at a half-life of 500 and 0.0033 at 1,000, against 0.0123 with no decay and 0.043 for an EWMA; on a stationary stream a half-life of 4,000 costs 0.00054 against 0.00045 (`g2.py`, `g1b.py`).
- A clock half-life on a session clock (390 one-minute rows, overnight and weekend gaps): a clock without `gap_cap` is refused with a clear message; with `gap_cap` of one step, a one-day half-life serves every row after the twentieth session at QLIKE 0.0007, and no session restarts the series (`g6.py`).
- `dcc` once started: RMSE of the served correlation 0.006 to 0.013 against the true path, and the online `(α, β)` within 0.003 of a two-step batch fit (`g5.py`).
- Cost: 1.15 µs a row for the started default, 2.7 with four horizons to 250 rows (`tm.py`).

### Leads not confirmed (GAR)

- Whether the rows withheld under a decay ([GAR-08](#gar-08)) would have been as good as their served neighbours: the variance of a withheld row is not available from outside; a build that reports it would settle it.
- `bank.coef()` returns numbers for a series that has served no row (a withheld fit's parameters) in one case and nulls in two others (`g3.py`, persistence 0.999 and 0.9998); whether a caller can tell a withheld fit's coefficients from a started one's was not followed up.
- The early cost of the doubling schedule ([GAR-03](#gar-03)) was sized with the likelihood-ratio cut fixed at its sixth try's value on a 128-row scan; an exact figure needs the library's own try at every row.
- The forecast-testing start of [GAR-01](#gar-01) was emulated with a frozen batch fit, not built: its behaviour with unequal weights, with inputs, and for EGARCH and FIGARCH (whose information has other flat directions) is not measured.
- FIGARCH, GARCH-X, variance targeting and asymmetric `dcc` starts were not run; their cuts are separate paths in `fit.rs` and `dcc.rs` and may wait longer or shorter than the plain forms.
- `deco.rs` (98 lines changed since 2026-12-13), `dist_fit.rs` and `tails.rs` were not reviewed.

<a id="area-hfq"></a>
## High-frequency models: realized, power_variation, rcov, hawkes, bars (HFQ)

### Coverage (HFQ)

Read: `crates/rheon-core/src/rcov.rs` (the noise and quarticity grids, `window_for`, `ring_for`,
`estimate`, `bandwidth`; about a quarter of the file), `realized/series.rs` (the read-out, lines
440 to 552), the builders' docstrings of `rcov`, `realized`, `power_variation`, `hawkes` and
`rp.stream.bars` in full, the `rcov` section of `docs/models/covariance-and-moments.md`, §8 of
`docs/REGIMES.md`, and the file histories. Not read line by line: `hawkes.rs`, `power_variation.rs`,
`rcov/spot.rs`, both `bars.rs` (these were tested from outside instead).

Ran, under the newest build unless stated: `e1_realized.py` (size of `bns` and of the Lee-Mykland
flag), `e6_bns_edge.py` (also under the build of 2026-12-11 and the 2.2.0 build), `e2_rcov.py` and
`e3_theta.py` (block estimators against a known integrated covariance at five noise levels),
`e7_clean_coarse.py` (the same on clean coarse returns; also under the build of 2026-12-11 and the
2.2.0 build), `r1_recheck_bandwidth.py` (also the build of 2026-12-13), `e5_spot.py` (the per-row
covariance on three clocks), `e4_hawkes.py` (simulated Hawkes process with known parameters),
`b1_bars.py` (bars and `power_variation` terms against plain definitions), `p1_cost.py` (cost per
row), `r2_refusal.py`. Outputs are beside the scripts, named by build.

Not covered: asynchronous ticks through `rp.stream.refresh_time` into `rcov`; jumps (power of `bns`
and of the Lee-Mykland flag, and `rcov` with jumps); stochastic volatility beyond a deterministic
intraday pattern; multivariate and marked Hawkes processes; `hawkes` windows; saved states of this
family; bars with sessions, cuts and step-backs; sessions and `gap_cap` inside a block of `rcov`.

### How this area got here (HFQ)

`rcov` is the oldest member (plan entry 50, 2026-09-06): Parzen realized kernel, modulated
pre-averaging and the plain sum, each written from its paper and later tied to a third-party
implementation at matching settings. `hawkes`, `realized`, `power_variation` and `bars` arrived
together between 2026-11-21 and 2026-11-23 (plan entries 498, 499, 555, 562), each "against the
definitions". The review of 2026-12-11 changed two things on 2026-12-13 (commits `536f7699b` and
`18c18b421`): the kernel's automatic bandwidth now de-biases its integrated variance and refines it
twice from the kernel itself, and `realized` multiplies bipower variation by the weight ratio
`W / PW`. The per-row covariance (`spot_bandwidth`, plan entry 789, 2026-12-22) is newer than the
2.2.0 release.

What the sum does to outputs today: the arithmetic is right everywhere it was tested. Every
`power_variation` term, every bar and the `bns` formula agree with a plain numpy definition to 1e-14
or better; the Hawkes fit recovers its parameters; the per-row covariance is unbiased on regular,
Poisson and bursty clocks and its stated relative variance holds. The repairs of 2026-12-13 hold: the
automatic bandwidth now tracks the noise through `xi2 = 0.1` (it stopped at 218 lags before).

The weak points are choices that were copied from a paper's configuration and then checked only
against that same configuration. Three of them shape default outputs. (1) The pre-averaging window
uses `theta = 1` for both of its forms; the project's benchmark and its third-party parity test run
only that value, where the estimator's standard deviation is 1.7 to 3.2 times what a smaller window
gives and does not respond to the noise level at all ([HFQ-02](#hfq-02)). (2) The kernel keeps the paper's
upward-biased noise estimate `RV / (2n)` on purpose, although the fix of 2026-12-13 put an unbiased
integrated variance next to it; on clean returns the default kernel therefore runs 7 to 20 lags it
does not need and reports a noise variance where there is none ([HFQ-03](#hfq-03)). (3) The `W / PW` factor
added on 2026-12-13 treats the missing bipower product as an average one; on a session with the
usual U-shaped volatility the missing mass sits at the two loud ends, and the day's `bns` stays
biased upward ([HFQ-01](#hfq-01)). The kernel's own noise bias is inherent in the published estimator but is
nowhere stated, and it has one sign on every block ([HFQ-04](#hfq-04)). On cost, the lag ring is sized for a
noise variance equal to the block's integrated variance, 6 to 47 times the lags a block ends up
using ([HFQ-05](#hfq-05)).

### Findings (HFQ)

<a id="hfq-01"></a>
#### HFQ-01: A day's `bns` is biased upward by 0.15 to 0.32 of its standard deviation at 39 and 78 returns a day (0.06 to 0.13 at 390) on a session with U-shaped volatility, because the `W / PW` factor assumes the two edge returns carry average variance

- **Kind:** theory, accumulated decision
- **Severity:** Medium. The jump test over a session, the documented use, rejects 8% to 13% of
  jump-free days at its 5% level and 2.8% to 4.8% at its 1% level at 39 and 78 returns a day, on
  the intraday pattern an equity session has. A test statistic that misstates its own size; the
  mean shift alone is 0.15 to 0.32 on the yardstick.
- **Where:** `crates/rheon-core/src/realized/series.rs:488-492` (the factor) and `:498-502` (the
  statistic) at `bf97942`; `realized`'s `bv_<t>` and `bns_<t>`.
- **What happens:** A window of `W` returns has `W` squares and `W - 1` adjacent products. In
  expectation `sum |r_j||r_{j-1}|` covers `sum sigma_j^2` less half of the first and half of the
  last `sigma^2` (to the order of the geometric-to-arithmetic mean ratio). The code restores the
  missing mass by `W / PW`, that is by one average return. When volatility is highest at the open
  and the close, the missing mass is `(sigma_1^2 + sigma_W^2) / 2`, several times the average, so
  `bv / rv` stays below 1 and `bns` has a positive mean of order `1 / sqrt(W)`.
- **Evidence:** `e6_bns_edge.py`. Gaussian returns, no jumps, deterministic volatility
  `1 + (ratio - 1) * 4 * (x - 0.5)^2` over the session, one `group` per day, `half_life=inf`, `bns`
  read after the day's last return (6,000 days; 2,000 at M = 390). The script's numpy copy of the
  documented formula agrees with the library to 1e-14, so this is the statistic and not an
  arithmetic slip. "Half-edge" is the same statistic with `rv - (r_1^2 + r_W^2) / 2` in place of
  `rv` and no `W / PW`.

  | open sd / midday sd | returns a day | library: mean, P(z > 1.645), P(z > 2.326) | half-edge: mean, P(z > 1.645), P(z > 2.326) |
  |---|---|---|---|
  | 1 (flat) | 78 | -0.024, 0.050, 0.012 | -0.025, 0.047, 0.012 |
  | 2 | 39 | +0.231, 0.097, 0.034 | +0.041, 0.064, 0.020 |
  | 2 | 78 | +0.153, 0.084, 0.028 | +0.008, 0.063, 0.020 |
  | 2 | 390 | +0.057, 0.055, 0.017 | -0.006, 0.051, 0.016 |
  | 3 | 39 | +0.320, 0.128, 0.048 | +0.025, 0.077, 0.024 |
  | 3 | 78 | +0.221, 0.098, 0.039 | +0.004, 0.065, 0.023 |
  | 3 | 390 | +0.125, 0.087, 0.031 | +0.028, 0.074, 0.026 |

  The statistic's standard deviation is 1.0, so the mean is the ratio on the yardstick. The
  half-edge form removes the mean; what is left (2.0% to 2.6% at the 1% level, against 1.2% at
  constant volatility) is the upper tail of the ratio statistic under changing volatility, not a
  location error.
- **How it got here:** The statistic had no finite-sample factor until 2026-12-13; the earlier
  finding VOL-03 measured `+1.28 / sqrt(W)` at constant volatility and proposed the weight form of
  `n / (n - 1)`, which commit `536f7699b` adopted. Its tests (`realized/vol03_tests.rs`) draw
  constant-volatility returns, where an average product is the right repair. The same factor is in
  the literature the docstring cites, so parity with the paper also passes.
- **Since:** every build. The build of 2026-12-11 (no factor) reads +0.288 on the row "2, 78";
  the 2.2.0 build and the newest read +0.153.
- **A better answer:** compare bipower variation with the realized variance of the same span: keep
  `rv` as reported, and inside `bns` (and for a `bv` meant to be compared with `rv`) use
  `rv - (w_first r_first^2 + w_last r_last^2) / 2`. A window already holds its oldest and newest
  return; under decay the oldest term has decayed to nothing and only the newest return's half is
  needed, which is one number of state. No assumption about the volatility's shape is then made.
- **Checked:** run (newest, 2.2.0, build of 2026-12-11)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-hfq-01).

<a id="hfq-02"></a>
#### HFQ-02: `rcov(kind="preavg")` at its default `theta = 1` has 1.7 to 3.2 times the standard deviation the same estimator gives with a shorter window (4.4 times the plain sum's on clean 390-return blocks), and does not respond to the noise level

- **Kind:** accumulated decision, theory
- **Severity:** Medium. Unbiased, but at 5,000 returns a block's variance carries a 12% to 20%
  standard deviation where 4% to 8% is available from the same code by one keyword; the
  documentation recommends this kind for noisy ticks.
- **Where:** `crates/rheon-core/src/rcov.rs:586-600` (`k_n = ceil(theta * n^0.6)` under `psd=True`,
  `floor(theta * sqrt(n))` under `psd=False`), the builder's `theta` (default 1.0) in
  `python/rheon/_spec_regimes.py`.
- **What happens:** The pre-averaging window trades noise against variance: the variance of the
  estimate grows with `k_n`, the residual noise falls with it, and the best `theta` grows with
  `sqrt(omega^2 / IV)`: in the table below it is 0.1 or less up to a noise variance half the tick
  variance, near 0.2 at 5 times and near 0.4 at 50 times. `theta = 1` is past the best value at
  every level tested. At 5,000 returns it makes windows of 166 rows (`psd=True`) and
  70 rows (`psd=False`), so a block has about 30 or 70 independent pre-averaged terms whatever the
  noise is. The third-party implementation the project uses as its parity reference defaults to
  `theta = 0.4` and gives 0.4 to 0.6 as the range from liquid to less liquid assets (read in its
  docstring).
- **Evidence:** `e3_theta.py`, `e2_rcov.py`, `e7_clean_coarse.py`. Two correlated Brownian motions,
  integrated variance 1 per block, Gaussian price noise of variance `xi2`, 300 blocks of 5,000
  returns; the table gives the RMSE of a block's variance against the truth (mean in brackets where
  it is off by more than 2%). `psd=True` is the default.

  | noise var / tick var | `psd=True` theta 1 (default) | theta 0.4 | theta 0.2 | `psd=False` theta 1 | theta 0.4 | theta 0.2 | theta 0.1 | kernel (default kind) |
  |---|---|---|---|---|---|---|---|---|
  | 0 | 0.195 | 0.122 | 0.085 | 0.125 | 0.078 | 0.056 | 0.043 | 0.059 |
  | 0.05 | 0.190 | 0.120 | 0.084 | 0.123 | 0.076 | 0.055 | 0.043 | 0.058 |
  | 0.5 | 0.201 | 0.127 | 0.089 | 0.130 | 0.081 | 0.059 | 0.045 | 0.071 |
  | 5 | 0.185 | 0.115 | 0.099 (1.05) | 0.118 | 0.082 | 0.069 | 0.079 | 0.099 (1.03) |
  | 50 | 0.196 (1.03) | 0.182 (1.13) | 0.530 (1.52) | 0.127 | 0.116 | 0.178 | 0.483 | 0.169 (1.08) |

  The default column is flat across a thousandfold range of noise: the window, not the data, sets
  the error. Against the plain sum on clean returns (`e7_clean_coarse.py`, 1,000 blocks): at 390
  returns a block the default pre-average reads a variance with sd 0.322 against 0.073 (4.4 times),
  at 2,340 returns 0.226 against 0.030.
- **How it got here:** `theta = 1` with the exponent 0.6 is the configuration of the estimator's
  paper for the positive semi-definite form; plan entry 50 (2026-09-06) took it for both forms. The
  parity test against the third-party library passes `theta = 1` explicitly, and the project's
  accuracy table (`docs/REGIMES.md` §8) runs only the default: its `preavg` cells read the same RMSE
  on clean and on noisy streams (0.113 and 0.113; 0.074 and 0.074), which is this finding seen from
  the inside, and its conclusion that `psd=False` "lowers RMSE across all four conditions" follows
  from the shorter window, not from the bias term.
- **Since:** every build. The default has not changed since 2026-09-06 (read); the build of
  2026-12-11, the 2.2.0 build and the newest give the same 390-return row to every digit printed
  (sd 0.322; `e7_clean_coarse.py`).
- **A better answer:** choose the window from the block, as the kernel does. The block already
  holds a noise variance and an integrated variance at the close; but the pre-averaged sums are
  accumulated per row, so the window must be known at the block's start. Two options that keep one
  pass: (a) a default of 0.4, the reference library's, which under `psd=False` is within 1.8 times
  the best RMSE in the table at every noise level (the present default is 2.9 times at low noise); (b) carry the previous closed block's `omega2 / iv` into the next block's window where
  `group_close` runs consecutive blocks. Whichever is chosen, state in the docstring that `theta`
  should scale with `sqrt(omega2 / IV)`, and add theta columns to the accuracy table.
- **Checked:** run (newest)

<a id="hfq-03"></a>
#### HFQ-03: The kernel's noise variance is `RV / (2n)`, which reads `IV / (2n)` when there is no noise, so the default `rcov` runs at least `2.66 * n^0.2` lags and has 2 to 3 times the plain sum's standard deviation on clean returns

- **Kind:** theory, accumulated decision
- **Severity:** Medium. The default kind on returns without microstructure noise (one-minute or
  five-minute bars) is unbiased but 2 to 3 times noisier than it needs to be, and the reported
  `rcov_omega2` shows a noise variance that is not there.
- **Where:** `crates/rheon-core/src/rcov.rs:301-321` (`noise`), `:1459-1492` (`bandwidth`,
  `h_from_iv`); the closed-group field `rcov_omega2`.
- **What happens:** `E[RV_dense / (2n)] = omega^2 + IV / (2n)`. The code comment calls the upward
  bias deliberate (it is the paper's conservative choice). With no noise, `xi2 = 1 / (2n)` and
  `H = ceil(3.5134 * (2n)^(-0.4) * n^(0.6)) = ceil(2.66 * n^0.2)`: 7 lags at 78 returns, 9 at 390,
  13 at 2,340, 15 at 5,000, 20 at 23,400, on data that needs none. Since 2026-12-13 the same
  function holds an unbiased integrated variance (the two-scale value and then the kernel's own
  diagonal), so the unbiased noise variance `(RV_dense - IV) / (2n)`, floored at 0, costs nothing.
- **Evidence:** `e2_rcov.py`, `e3_theta.py`, `e7_clean_coarse.py`, `r1_recheck_bandwidth.py`.
  Integrated variance 1 per block; "rule's H" is the documented formula at the true noise.

  | returns | noise var / tick var | `rcov_omega2` (truth) | H used | rule's H | kernel, RMSE of a block's variance | kernel at the rule's H | plain |
  |---|---|---|---|---|---|---|---|
  | 78 | 0 | 6.4e-3 (0) | 7.0 | 0 | 0.318 | 0.171 (H = 1) | 0.160 |
  | 390 | 0 | 1.28e-3 (0) | 9.3 | 0 | 0.167 | 0.077 (H = 1) | 0.073 |
  | 2,340 | 0 | 2.1e-4 (0) | 13.1 | 0 | 0.081 | 0.031 (H = 1) | 0.030 |
  | 5,000 | 0 | 1.00e-4 (0) | 15.1 | 0 | 0.059 | 0.021 (H = 1) | 0.020 |
  | 5,000 | 0.05 | 1.10e-4 (1e-5) | 15.8 | 5.8 | 0.058 | 0.041 (H = 6) | biased |
  | 5,000 | 0.5 | 2.00e-4 (1e-4) | 19.7 | 14.6 | 0.071 | 0.064 (H = 15) | biased |
  | 5,000 | 5 | 1.10e-3 (1e-3) | 38.3 | 36.7 | 0.099 | 0.098 (H = 37) | biased |

  The effect is gone once the noise variance is several times the tick variance; below that the
  bandwidth is set by `n`, not by the data. On the yardstick the estimate is unbiased; the cost is
  efficiency (variance 4 to 9 times the plain sum's on clean data) and a misreported diagnostic.
- **How it got here:** The noise estimate is plan entry 50's (2026-09-06), from the paper. The
  earlier findings VOL-01 and RVL-01 repaired the other half of `xi2` (the integrated variance) on
  2026-12-13 and left the numerator as it was; `rcov_vol01_tests.rs` tests noisy blocks only.
- **Since:** every build run. At 390 clean returns the build of 2026-12-11 uses 9.6 lags (RMSE
  0.168), the 2.2.0 build and the newest 9.3 (0.167); at 23,400 the build of 2026-12-13 uses 20.9
  and the newest 20.3. The noise estimate itself is plan entry 50's.
- **A better answer:** inside `bandwidth`, after each pilot pass, set
  `omega2 = max((RV_dense - IV_pass) / (2 * n_dense), 0)` and let `H = 0` or 1 follow when it is 0;
  report that value as `rcov_omega2` (or add it beside the present one). The paper's argument for
  the upward bias is protection against too small a bandwidth; the two-pass pilot now provides
  that from the data.
- **Checked:** run (newest for the table; builds of 2026-12-11 and 2026-12-13 and the 2.2.0 build for the bandwidth on clean returns)

<a id="hfq-04"></a>
#### HFQ-04: The realized kernel's variances are biased upward by `12 * n * omega^2 / (H + 1)^2` on every block (3% to 10% at the automatic bandwidth, 0.3 to 0.6 of a block's standard deviation, once the noise variance is 5 or more times the tick variance), and nothing reports it

- **Kind:** theory
- **Severity:** Medium. Inherent in the published estimator and bounded, but it has the same sign on
  every block, so averages over days do not remove it, and correlations read low by the same
  proportion; the docstring's own example prints it (variance 0.51 against a truth of 0.50, where
  the term below predicts +0.011).
- **Where:** `crates/rheon-core/src/rcov.rs:1334-1353` (the kernel sum); `docs/models/covariance-and-moments.md`
  and the builder's Notes, which describe the kernel as robust to noise without a bias term.
- **What happens:** With noise, `E[Gamma_0] = IV + 2 n omega^2` and `E[Gamma_1] = -n omega^2`. The
  Parzen weight at lag 1 is `1 - 6 / (H + 1)^2 + ...`, not 1, so
  `E[K] - IV = 2 n omega^2 (1 - k(1 / (H + 1))) = 12 n omega^2 / (H + 1)^2`. At
  `H = c* xi^(4/5) n^(3/5)` this is `0.97 * xi^(2/5) * n^(-1/5)` of the integrated variance: it
  falls only with the fifth root of the block length. Covariances are not biased (independent
  noise), so correlations fall by the same factor.
- **Evidence:** `e2_rcov.py` (300 blocks of 5,000) and `r1_recheck_bandwidth.py` (24 blocks of
  23,400), truth 1 and correlation 0.5.

  | returns | noise var / tick var | H used | mean variance (se) | `12 n omega^2 / (H + 1)^2` | sd of a block | bias / sd | mean correlation |
  |---|---|---|---|---|---|---|---|
  | 5,000 | 0.5 | 19.7 | 1.010 (0.003) | 0.014 | 0.070 | 0.14 | 0.494 |
  | 5,000 | 5 | 38.3 | 1.033 (0.004) | 0.039 | 0.094 | 0.35 | 0.476 |
  | 5,000 | 50 | 90.7 | 1.082 (0.006) | 0.071 | 0.147 | 0.56 | 0.458 |
  | 23,400 | 23 | 92.8 | 1.036 (0.011) | 0.032 | 0.077 | 0.47 | 0.485 |
  | 23,400 | 234 | 231 | 1.035 (0.016) | 0.052 | 0.112 | 0.31 | 0.478 |
  | 23,400 | 702 | 351 | 1.095 (0.022) | 0.068 | 0.151 | 0.63 | 0.447 |

  The closed form (at the true `omega^2`) is within two standard errors of the measured excess in
  every row. Over 20 blocks the bias is 1.4 to 2.8 standard errors of the mean in rows two to six.
- **A better answer:** report the term. Everything in it is in state at the close: emit
  `rcov_noise_bias_<feature> = 12 * n * omega2 / (H + 1)^2` with the unbiased `omega2` of [HFQ-03](#hfq-03), so
  a user can subtract it from the diagonal (and recompute correlations) where positive
  semi-definiteness is not needed, and say in the Notes that the kernel's variance is high by that
  amount. A flat-top kernel removes the term at the price of the guarantee; `power_variation`
  already offers one for a single series.
- **Checked:** run and derived (newest)

<a id="hfq-05"></a>
#### HFQ-05: The kernel's lag ring is sized for a noise variance equal to the block's integrated variance, so each row pays for 6 to 47 times the lags its block uses (36 microseconds a row at 10 features and 23,400 rows)

- **Kind:** performance, accumulated decision
- **Severity:** Medium. A cost several times what the estimate needs, at the default; the keyword
  that avoids it (`max_bandwidth`) requires knowing the answer.
- **Where:** `crates/rheon-core/src/rcov.rs:614-627` (`ring_rows`: `ceil(3.5134 * block_rows^0.6)`),
  `:1574-1630` (the lagged products per row).
- **What happens:** Every row adds its outer product with each of the last `ring` rows, `ring * k^2`
  multiply-adds, because the bandwidth is known only at the close. The ring is the bandwidth at
  `xi = 1`. A block's bandwidth at realistic noise is far below it: 31 of 1,470 lags in the run
  below (noise variance equal to the tick variance), 93 at a noise variance 23 times the tick
  variance, 231 at 234 times.
- **Evidence:** `p1_cost.py`, process CPU time on one thread, minimum of five, two blocks of 23,400
  rows (the timing includes building the bank and is one run of five repeats: read the ratios).

  | features | kernel, default ring (1,470) | kernel, `max_bandwidth=300` | preavg | plain | H used |
  |---|---|---|---|---|---|
  | 2 | 3.5 us/row | 1.5 | 2.8 | 0.7 | 31 |
  | 5 | 13.7 | 3.9 | 2.5 | 0.8 | 31 |
  | 10 | 35.9 | 7.8 | 3.5 | 0.6 | 31 |

  The bandwidth used is the same under both rings.
- **How it got here:** Plan entry 50 sized the ring by the rule's own upper bound so that no
  bandwidth would ever be clipped; plan entry 584 (2026-12-02) and 700 (2026-12-12) then held the
  ring's bytes to the group's cap (256 MiB of lagged products at most). The earlier finding RVL-01
  noted that the ring and the then-floor disagreed about the largest noise worth serving; the floor
  was removed and the ring kept.
- **A better answer:** two options. (a) Keep the block's returns instead of all lagged products
  when that is smaller (`n * k` doubles against `(ring + 1) * k^2`: smaller from about 16 features
  up at 23,400 rows; at 2 features 374 KB against 47 KB), and form `Gamma_h` for `h <= H` at the
  close: `n * H * k^2` once instead of `n * ring * k^2`.
  This needs a byte cap on the block, which `block_rows` and `max_state_bytes` already give. (b)
  Cheaper: size the default ring at `xi2 = 0.01` (`0.158` of the present depth, 233 lags at 23,400
  rows), which already covers a noise variance 234 times the tick variance, and report a clipped
  bandwidth as now.
- **Checked:** run (newest)

<a id="hfq-06"></a>
#### HFQ-06: A `gap_cap` that binds on a few percent of a Hawkes stream's steps moves the base rate by several standard errors, with no warning

- **Kind:** accumulated decision
- **Severity:** Low. Documented in the docstring; the keyword is required with a clock, so every
  user must pick a value, and a value natural for the other models is wrong here.
- **Where:** the shared `gap_cap` rule as `hawkes` applies it (`crates/rheon-core/src/hawkes.rs`;
  by the docstring, base rates and kernel decays run on the capped step; the code path was not
  read); `rp.spec.hawkes`.
- **What happens:** Elsewhere a capped gap only limits decay. For a point process the quiet time is
  the data: capping a step removes exposure, so the base rate rises and the branching ratio falls.
- **Evidence:** `e4_hawkes.py`, one node, `mu = 0.5`, `alpha = 0.6`, `beta = 2`, 5,000 clock units
  (about 6,300 events, mean step 0.8), `half_life=inf`:

  | `gap_cap` | share of steps capped | `mu` (truth 0.5) | `alpha` (truth 0.6) |
  |---|---|---|---|
  | 1e9 | 0 | 0.496 | 0.600 |
  | 5 | 2.4% | 0.553 | 0.585 |
  | 1 | 21% | 1.565 | 0.339 |

  The sampling sd of `mu` at this length is about 0.02 (40 repeats at 2,000 units gave 0.031), so
  the middle row is off by more than 2 sd (one path). No warning was raised in any row.
- **A better answer:** for `hawkes`, count the capped steps and raise the readiness warning the
  library already uses for other silent limits when the share passes a small fraction; or let
  `gap_cap` be optional for this model with the meaning "a break", since a capped step has no
  sensible reading as exposure.
- **Checked:** run (newest)

### Earlier findings rechecked (HFQ)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| VOL-01 | fixed | run, build of 2026-12-13 and newest (`r1_recheck_bandwidth.py`) | At 23,400 returns the bandwidth follows the rule at the true noise: 93 (rule 93), 231 (233), 351 (361), 571 (585). The residual of the noise estimate at low noise is [HFQ-03](#hfq-03). |
| RVL-01 | fixed | run, same script | Build of 2026-12-13: H stuck at 218 and 219 for `xi2` 0.03 and 0.1, mean variance 1.21 and 1.64. Newest: H 351 and 571, mean variance 1.10 and 1.10 (what remains is [HFQ-04](#hfq-04)'s term). |
| RVL-02 | fixed | read (`rcov.rs:1463-1500`) and run (`r2_refusal.py`) | The small-sample factor `1 / (1 - n_sparse / n_dense)` is applied; `iv_stride <= noise_stride` is refused when the spec is built. |
| VOL-03 | fixed at constant volatility; not on a U-shaped session | run (`e1_realized.py`, `e6_bns_edge.py`) | Flat volatility: mean of `bns` between -0.02 and +0.05 at 39, 78 and 390 returns. With an intraday pattern the factor under-corrects: [HFQ-01](#hfq-01). |
| RVL-03 | stands | run (`e1_realized.py`) | `tv` and `tq` read 0.944 and 0.941 of the truth at 38 returns, 0.976 and 0.977 at 77, 0.992 and 0.987 at 389: low by two parts in W. The docstring now says tripower sums carry no factor and that `power_variation` applies none. |
| RVL-05 | stands, documented | read | The docstring now tells the user to pass stale intervals as null, not 0, and says uneven spans depress `bv`. No count-free correction was added. Not rerun. |

### Checked and found sound (HFQ)

- `realized.bns_<t>` equals its documented formula to 2e-14 on 42,000 simulated days (`e6_bns_edge.py`); at constant volatility its mean is 0 within 2 standard errors and its 5% and 1% rejection rates are 5.1% to 5.4% and 1.0% to 1.4% at 39, 78 and 390 returns a day (`e1_realized.py`).
- `bns` under decay (`half_life` 20, 100 rows) on a long Gaussian stream: mean -0.02 and 0.00, sd 0.95 and 0.97, 5% rate 5.2% and 4.8% (`e1_realized.py`).
- The Lee-Mykland flag at the default `lm_alpha=0.01`, no jumps, constant volatility: days with any flag 0.6% (78 returns), 1.1% (390), 1.5% (390 with `lm_window_rows=78`), 1.1% (`lm_window_rows=270`) of 2,000 days (`e1_realized.py`).
- `realized.rv`, `bv` at constant volatility: 0.995 to 1.002 of the truth (`e1_realized.py`).
- `power_variation`: realized variance, normalized bipower, normalized tripower quarticity, Parzen kernel, flat-top Parzen kernel, 5-step subsampled variance and a Bartlett kernel on 3-step returns equal their definitions in numpy to 6e-16 (`b1_bars.py`).
- `rp.stream.bars`: count bars, sum bars (thresholds crossed and carry) and imbalance bars equal a plain loop exactly on 5,000 ticks (`b1_bars.py`).
- `rcov(kind="plain")` without noise, and both `preavg` forms at every noise level up to a noise variance 5 times the tick variance, are unbiased for the integrated variance and covariance (means 0.987 to 1.000, each within 2 standard errors); `psd=False` stays unbiased at 50 times, `psd=True` reads 1.03 there (`e2_rcov.py`).
- The automatic bandwidth tracks the rule at the true noise within 5% from a noise variance 5 times the tick variance upward, at 5,000 and 23,400 returns (`e2_rcov.py`, `r1_recheck_bandwidth.py`).
- `rcov(spot_bandwidth=)`: `"plain"` and `"lag1"` are unbiased (0.988 to 1.000) on regular, exponential and bursty clocks; the measured relative variance matches the docstring's `q / h` and `(q + 2m) / h` within 10% without noise; `"plain"` under noise reads `+2w / m` as stated and `"lag1"` removes it (0.988 to 1.000); no negative variance was served; nothing was withheld after warm-up (`e5_spot.py`).
- `hawkes`: over 40 simulated paths the base rate reads 0.502 (sd 0.031, truth 0.5) and the branching ratio 0.601 (sd 0.020, truth 0.6); the pre-row intensity on a grid of non-event rows has mean 1.272 against 1.259 and correlation 0.99992 with the true intensity; only the first 23 rows (6 events) are withheld; with decay (`half_life` 200 and 1,000) the mean intensity stays right and its RMSE is 0.098 and 0.052 (`e4_hawkes.py`).
- `realized` has no default `half_life` and `hawkes` no default `gap_cap` under a clock: each call without one is refused with a message that names the choice (run; `e4_hawkes.py`, and the first version of `e1_realized.py`). By the docstrings `hawkes` also requires its kernels. No inherited default decides the memory of these outputs.
- Cost per row, one thread: `realized` 0.33 us, with a 390-row window 0.38 us, `power_variation` with three terms 0.53 us, `hawkes` with one node and two kernels 0.50 us (`p1_cost.py`).

### Leads not confirmed (HFQ)

- The kernel with `jitter=2` reads 0.970 (se 0.007) of the integrated variance at 78 returns a block and 0.995 (0.004) at 390 (`e7_clean_coarse.py`): the jittered end points drop about one return's variance at each end and the estimate is not rescaled by `n / rcov_n`. Below 0.1 of a block's sd; a rescale would settle it.
- The Lee-Mykland flag fired on 2.0% of 400 days at 2,340 returns with `lm_window_rows=200` (nominal 1%, se 0.5%), and its threshold's `n` is the main sums' Kish count, which under `half_life=inf` grows with the stream: more days, and a look at what `n` should be under decay, would settle whether the family-wise level holds at long sessions.
- With `lm_window_rows` unset and `half_life=inf`, the local volatility is the mean over the whole group so far; on a session with an intraday pattern or on a long stream with volatility clustering this should flag ordinary returns. Not run.
- `hawkes` with two kernels a decade apart around the true decay (0.5 and 5 for a truth of 2) reads a summed branching ratio of 0.673 against 0.6 and an intensity RMSE of 0.25 against 0.03 with the true decay (`e4_hawkes.py`, one path): expected from misspecification, but the docstring's advice ("two or three rates a decade apart cover short and long memory") deserves a measured statement of what it costs.
- `"lag1"` per-row covariance under noise has a relative variance of 0.082 against the docstring's 0.060 at `h = 50` on a regular clock (the stated value is for no noise); the gate `V < D^2` does not see the noise, so with heavy noise and a short bandwidth it may serve rows whose standard error exceeds the variance. Not measured at heavy noise.
- Asynchronous ticks, jumps inside a block of `rcov`, sessions and breaks inside a block, and saved states of this family were not run.

<a id="area-mom"></a>
## Moments, covariance, PCA and dependence (MOM)

### Coverage (MOM)

Read: the module headers and the gates of `crates/rheon-core/src/streampca.rs` (lines 1-100,
400-500, 800-830), the header and the intensity functions of `shrink.rs` (1-330), the re-binning
path of `dependence.rs` (1310-1330, 1651), the builders' docstrings for `ew_cov`, `pca`,
`ewm_moments`, `marginal` and `dependence` in full, `docs/models/covariance-and-moments.md` for the
same five, and the commit list of the family's files since 2026-12-13. Not read line by line:
`ewcov.rs` (5,053 lines), `ewm_moments.rs`, `marginal.rs`, `margbins.rs`, `marglag.rs`,
`ewlagcov.rs`, `ewdiag.rs`, `window_moments.rs`; these were tested through their outputs only.

Run, under the newest build unless said: 14 scripts (named in each entry) on `ew_cov` (bias,
precision outputs, lagged correlations, shrinkage, degenerate columns, cost), `pca` (against the
exact components of `ew_cov`, tied spectra by tail weight, one factor plus tied noise),
`ewm_moments` (bias and `se_` calibration at three half-lives and three laws), `marginal` (null
calibration of `t_stat`, slopes against numpy) and `dependence` (bias, drifted margins, rank
measures against scipy). The default-gate script also ran under the builds of 2026-12-11,
2026-12-13 and 2.2.0; the factor-plus-noise `pca` script under those of 2026-12-11 and 2.2.0; the
drift script under 2.2.0.

Not covered: `ew_class`, `deco`, `rcov`, `audit`, `spectral`; `marginal`'s bins, lags beyond one
calibration run, shards and windows; `ew_cov` under `window_size`; `pca` with `ccipca` and `oja`;
the window operators `ewm_var`, `ewm_std`, `ewm_moments` in `with_windows`; saved states; the
Rust tests (read for none of the above); memory per group.

### How this area got here (MOM)

`ew_cov` is the oldest model in the repository (the first contract commit, 2026-08-30); its
default `min_weight = len(features) + 1` dates from the first written spec reference
(2026-09-16) and mirrors the regression family's "unknowns plus one" floor. Shrinkage arrived on
2026-11-24 (plan entry 511) toward `mu * I`, was moved to a diagonal target after the first round
of this review (COV-01), and its Ledoit-Wolf intensity was corrected to the off-diagonal form on
2026-12-13 (`e30b569`, answering SHR-01). On 2026-12-15 (plan entry 753, `393f60e`) every default
`min_weight` floor was changed to read Kish's size instead of the weight sum; for `ew_cov` that
roughly halved the half-life at which the default floor can never be met, but left the floor
itself, which no statistic of `ew_cov` needs ([MOM-03](#mom-03)).

Streaming `pca` came on 2026-11-22 (plan entry 505) with an eigenvalue-separation gate in place
of any row-count floor, in line with the repository's rule against row counts as an answer to
early-data problems. On 2026-12-02 (plan entry 584, `0826971`) the gate's critical value was
scaled by a kurtosis factor after it was measured to open too often on heavy tails; the
measurement recorded in the module header is at a tie between the kept directions on 200 and
2,000 rows. On 2026-12-06 (plan entry 680) that factor was made unit-free. The gate is now the
only thing standing between a user and a component, and it is both too loose and too tight:
on wide heavy-tailed panels it writes directions that are not identified on a third to nine
tenths of rows ([MOM-01](#mom-01)), and on a close but real pair it withholds components that are more
accurate than the ones it serves beside them ([MOM-04](#mom-04)).

`dependence` (2026-11-27) learns its bin edges once in a warm-up. On 2026-12-02 (plan entry 584,
`3e1c855`) re-learning was added, but only where a hard window already stores values for a rank
measure. Under a half-life, the setting meant for streams that move, the edges stay those of
the first 1,280 rows for the life of the group ([MOM-02](#mom-02)). The default measure was moved from
plug-in to Miller-Madow mutual information after COV-02; that holds.

The sum: the arithmetic of this family is sound wherever it was checked against an outside
reference (numpy, scipy, scikit-learn agree to 9 to 16 digits; see "Checked and found sound").
What history has left are three gates and one frozen calibration that decide whether and what a
user sees: `pca`'s separation gate, `ew_cov`'s inherited floor, and `dependence`'s one-time bin
edges.

### Findings (MOM)

<a id="mom-01"></a>
#### MOM-01: `pca`'s separation gate writes unidentified components on heavy-tailed panels: with one real factor and tied noise, the default second component is written on 7% to 90% of rows, against a stated 1%

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults (`n_components=2`, `method="svd"`, `min_weight=0`) on an
  ordinary shape (one dominant factor, elliptical heavy-tailed rows, 20 to 200 columns) the gate
  that is documented as holding "near 1%" passes a direction no data identifies on a large share
  of rows, and withholds the real first component on up to 30% of them.
- **Where:** `crates/rheon-core/src/streampca.rs:66-90` (the test and its recorded sizes),
  `:423-436` (`kurtosis_scale`), `:803` (`separated`); `docs/models/covariance-and-moments.md`
  "When a component is written".
- **What happens:** a component is written when Anderson's likelihood ratio for the equality of
  two eigenvalues, `(n - 1) ln(((l + m)/2)^2 / (l m))`, passes `9.21 (1 + kappa)`, with `kappa`
  read from the fourth moments along the kept directions. The chi-squared reference with two
  degrees of freedom is the law of that ratio for one pair of equal population eigenvalues set
  apart from the rest. In a panel the tied set is the `k - 1` noise eigenvalues, the model keeps
  only `n_components + 1` directions, and the two it compares are the largest and second largest
  of the tied set. On Gaussian rows those two are close and the gate stays shut (0.0% to 0.8% at
  20 to 1,000 columns). On elliptical heavy-tailed rows one row with a large common scale lifts a
  single direction by about `b * s^2 * k` (`b` the row's share of the weight, `s^2` its scale,
  `k` the columns), which grows with the width; that direction is then "separated" from its
  neighbour until the row decays. The kurtosis factor does not cover this, and it also raises the
  bar for the real component: at 200 columns the true factor is withheld on 16% to 30% of rows.
- **Evidence:** `e12_pcafac.py` (default `pca`; eigenvalues 6, 1, 1, ...; rows multiplied by a
  common inverse chi-square scale, so the covariance and its eigenvectors are unchanged; 4 streams
  of 8,000 rows; share of rows past 500). The second component is not identified in any of them.

  | columns | rows' law | half-life 250: pc0 written | pc1 written | no decay: pc0 written | pc1 written |
  |---|---|---|---|---|---|
  | 20 | normal | 1.000 | 0.003 | 1.000 | 0.000 |
  | 20 | t(5) | 1.000 | 0.071 | 1.000 | 0.000 |
  | 20 | t(4) | 1.000 | 0.198 | 1.000 | 0.009 |
  | 50 | t(8) | 1.000 | 0.106 | 1.000 | 0.155 |
  | 50 | t(5) | 0.998 | 0.307 | 1.000 | 0.081 |
  | 50 | t(4) | 0.956 | 0.398 | 1.000 | 0.481 |
  | 200 | normal | 1.000 | 0.000 | 1.000 | 0.000 |
  | 200 | t(8) | 0.988 | 0.296 | 1.000 | 0.127 |
  | 200 | t(5) | 0.837 | 0.371 | 0.978 | 0.846 |
  | 200 | t(4) | 0.706 | 0.291 | 0.943 | 0.904 |

  `e11_pcatail.py` (covariance the identity, nothing identified; share of all rows with pc0
  written): t(5) rows 0.0% to 3% at 5 columns, 8% to 23% at 20, 25% to 34% at 50; t(4) at 50
  columns 32% to 58%; independent t(3) columns at 50 columns 30% to 45%. Normal rows: at most
  0.8%. The header's own figures (1.05% at t(5) on 200 rows) are reproduced only in the narrow
  case.
- **How it got here:** plan entry 505 (2026-11-22) chose a significance test over a row floor;
  plan entry 584 (2026-12-02) measured 13% to 15% false openings at t(5) and added `1 + kappa`,
  checked at a tie among the kept directions; the docstring then set `min_weight` to 0 "because
  each component uses an eigenvalue separation gate". The repair was validated beside the input
  it was written for (few columns, all tied directions kept) and inherited by wide panels, where
  the compared pair is the extreme of many.
- **Since:** the build of 2026-12-11 and the 2.2.0 build give the same table to three digits
  (`e12_pcafac.py`); the gate's code has not changed since 2026-12-06.
- **A better answer:** test the kept eigenvalue against the edge of the noise bulk rather than
  against its neighbour's point value: with `gamma = k / n` and noise level `sigma^2` from
  `(trace - sum of kept) / (k - q)`, a direction is identified when its eigenvalue passes
  `sigma^2 (1 + sqrt(gamma))^2` by a margin (the same edge `rheon.corr.mp_edge` computes). For
  heavy tails, read the kept direction's variance from a bounded score (Tyler's or a Huber
  weight on `|d|^2 / trace`) so one row cannot make a direction. Until then, say in the builder
  that the stated size holds for Gaussian rows and narrow inputs only.
- **Checked:** run (builds of 2026-12-11, 2.2.0, newest)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-mom-01). The practical threshold is tails at least as heavy as t(5), or 200 columns; at t(8) and 20 to 50 columns the share is 1% to 4%. Without decay the share is decided by the seed (0% to 99% at 20 columns and t(4)): one early extreme row sets the rest of the stream. In the released 2.2.0.

<a id="mom-02"></a>
#### MOM-02: `dependence` under a half-life keeps the bin edges of its first 1,280 rows for ever, so mutual information decays toward 0 as a margin drifts while the dependence is unchanged

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. A plausible setting (`half_life`, the one meant for moving streams) on a
  realistic margin (a volume that grows, a level that trends) gives a reading 9% to 95% low with
  no warning and no `withheld_reason`; at the pure defaults (no decay, stationary margins) the
  reading is right.
- **Where:** `crates/rheon-core/src/dependence.rs:1318-1328` and `:1651` (`relearn_edges`, reached
  only where a window's values are kept for a rank measure); `python/rheon/_spec_dependence.py`
  Notes, "Per-column warm-up and window re-binning".
- **What happens:** quantile edges are learned once from `bin_warm_rows` (1,280 at 16 by 16 bins).
  The tables decay; the edges do not. When a column's scale or level moves, later rows crowd into
  a few of the old bins, the table loses resolution, and the reading falls. Mutual information is
  invariant to any monotone change of a margin, so the truth does not move. Re-learning exists,
  but only under `window_rows` or `window_size` with `spearman`, `kendall` or `xi` also asked for.
- **Evidence:** `e7_depdrift.py` (`y = 0.6 x + 0.8 e`, true MI 0.2231, about 0.212 after 16 by
  16 binning; 12 streams of 20,000 rows; `mi_mm` at rows 2,000 and 19,999; sampling sd at the
  last row 0.012 to 0.018):

  | margin of `x` | `half_life=500`: row 2,000 | row 19,999 | `window_rows=1500`, MI only: row 19,999 |
  |---|---|---|---|
  | stationary | 0.219 | 0.210 | 0.219 |
  | scale doubles over the stream | 0.212 | 0.192 | 0.196 |
  | scale times 4 | 0.218 | 0.175 | 0.198 |
  | scale times 10 | 0.214 | 0.142 | 0.186 |
  | level trends by 1 sd | 0.217 | 0.186 | 0.212 |
  | level trends by 3 sd | 0.212 | 0.012 | 0.082 |

  The loss at a tenfold scale is 5 sampling sds, at a 3 sd trend 16. With edges re-learned
  (`e7b.py`: `window_rows=1500`, `measures=["mi_mm", "spearman"]`, `rank_every_rows=250`) the
  same streams read 0.205 to 0.233 throughout. No warning is raised in any case.
- **How it got here:** the model shipped on 2026-11-27 with one-time edges; plan entry 584
  (2026-12-02) added re-learning where the window's values were already in memory for the ranks,
  the cheapest place to add it under the bounded-state rule. A decayed table keeps no values to
  re-learn from, so the commonest non-stationary configuration was left with the first rows'
  edges, and the note in the builder describes only the end state ("drifts into a single bin
  emits null").
- **Since:** the 2.2.0 build shows the same numbers (`e7c.py`: 0.139 at tenfold scale, 0.016 at
  a 3 sd trend). The build of 2026-12-11 has a different default measure and was not run.
- **A better answer:** keep a decayed quantile sketch per column (the repository already has one
  for `ewm_quantile`) and re-cut the edges on a cadence, re-binning the table by interpolation or
  restarting it over one half-life; or bin on the decayed rank transform. Failing that, raise the
  existing readiness warning when a column's outer two bins hold more than, say, twice their
  design mass under decay, and say in the builder that under `half_life` the edges are never
  re-learned.
- **Checked:** run (newest and 2.2.0 builds)

<a id="mom-03"></a>
#### MOM-03: `ew_cov`'s default `min_weight = len(features) + 1` withholds every statistic, means and variances included, whenever the half-life is under about a third of the column count

- **Kind:** accumulated decision
- **Severity:** Medium. Categorical (every row null) at a default, on a common shape (100 assets,
  a 30-row half-life); a readiness warning names the cause and the cure, so it is not silent.
- **Where:** `python/rheon/_spec.py:2911` (the default); `crates/rheon-core/src/ewcov.rs:3948-3970`
  (the comparison with Kish's size).
- **What happens:** the floor is the regression family's "one more row than unknowns". No
  statistic of `ew_cov` needs it: a mean needs one row, a variance or correlation two, and the
  statistics that invert the matrix (`partial_corr`, `mahal`, `loglik`) are refused without
  `precision_prior`, which makes the matrix invertible from the first row. Under decay Kish's
  size tops out near `2.89 * half_life`, so with `k` columns and `half_life < (k + 1) / 2.89`
  the gate is never met.
- **Evidence:** `e1_bias.py` (independent normal columns, 6,000 rows, `stats=["var", "mean"]`,
  everything else default): 5 columns at half-life 2, 10 at 2, 60 at 20, 100 at 30: 100% of rows
  `below_min_weight`. With the floor met (5 columns at half-life 5 or 20, 100 at 60) the mean of
  `var` over rows past 500 is 1.003, 1.008, 0.997 against a truth of 1, so the withheld numbers
  would have been right.
- **How it got here:** the default was written for the first spec reference (2026-09-16) beside
  the regression builders. Plan entry 753 (2026-12-15) changed what the floor is compared with,
  from the weight sum (about `1.44 * half_life`) to Kish's size (about `2.89 * half_life`),
  which moved the boundary but kept the floor.
- **Since:** the builds of 2026-12-11 and 2026-12-13 withhold all rows in the same cases and
  also at 100 columns and half-life 60 (weight sum 87 against 101); the 2.2.0 and newest builds
  serve that one.
- **A better answer:** default `min_weight = 2` for `mean`, `var`, `std`, `cov`, `corr`,
  `raw_cov`, `lag_corr`; keep a larger floor only for readings that need a well-conditioned
  matrix and have no prior (none today), or tie it to the shrinkage setting.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0, newest)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-mom-03).

<a id="mom-04"></a>
#### MOM-04: `pca` withholds a close but real pair of components that are more accurate than the component it serves beside them, and withholds their variances with them

- **Kind:** theory, accumulated decision
- **Severity:** Medium. On a realistic spectrum (two factors 8 and 6.5 over unit noise, 50
  columns, half-life 250) the first two components are null on 36% to 40% of rows although their
  directions are within about 9 degrees of the truth; the third, at 14 to 21 degrees, is served
  on every row.
- **Where:** `crates/rheon-core/src/streampca.rs:803` (`separated`) and `:493-506` (all four
  fields of a component are withheld together).
- **What happens:** the gate asks whether equality of two eigenvalues can be rejected at 1%, not
  how well a direction is known. A pair whose ratio is 1.23 at Kish's size 721 sits at the
  threshold (`720 * ln(1.0107) = 7.7` against 9.21), so it flickers between served and withheld,
  while its angular standard error, `sqrt(l m / (n (l - m)^2))`, is about 0.18 rad. A component
  far from its neighbours but small against the noise passes easily and is less accurate.
  `pc<j>_var` and `pc<j>_share` are identified whether or not the direction is, and the plane of
  the pair is well determined; all are withheld.
- **Evidence:** `e2_pca.py`, case E (seed 4; exact components from `ew_cov(pca=3)` on the same
  rows as the reference): late half of 8,000 rows, pc0 and pc1 null on 35.8% of rows; on those
  rows the exact pc0 and pc1 are a median 9.3 and 9.6 degrees from the true loadings; pc2 is
  served on 100% of the late rows at 14.3 degrees (streaming) and 21.1 degrees (exact) on the
  last row. On the other cases (eigenvalues 8, 4, 2 and 20, 8, 4) nothing is withheld past the
  first 3.5% of rows and the streaming components match the exact ones (variances within 1% to
  3%, angles equal or better).
- **How it got here:** the same choice as [MOM-01](#mom-01) (plan entry 505): one test for "identified",
  read as a significance level. Together with [MOM-01](#mom-01) the gate withholds accurate components and
  serves unidentified ones, depending on tails and width rather than on accuracy.
- **A better answer:** write `pc<j>_var` and `pc<j>_share` whenever the variance is estimated;
  gate loadings and scores on the estimated angular error (the formula above, summed over
  neighbours, scaled by `1 + kappa`) against a stated tolerance, or emit that error as a field
  and let the user threshold it.
- **Checked:** run (newest build)

<a id="mom-05"></a>
#### MOM-05: `ew_cov(pca=...)` re-decomposes the matrix on every row by default: 1.4 ms a row at 100 columns against 30 microseconds when refreshed every 50 rows

- **Kind:** performance
- **Severity:** Medium. A cost 48 times what a bounded refresh needs at 100 columns, at the
  default; 6.9 ms a row at 200 columns.
- **Where:** `python/rheon/_spec.py:2818` (`pca_every` default: every row).
- **What happens:** an `O(k^3)` eigendecomposition beside an `O(k^2)` update, on each row.
- **Evidence:** `t1.py` (one thread, process CPU time, 4,000 rows, minimum of three):

  | columns | `stats=["var"]` | `+ pca=2` (default cadence) | `+ max_rows_between_pcas=50` | `pca` model, 2 components |
  |---|---|---|---|---|
  | 10 | 0.9 us | 12.2 us | 1.5 us | 2.0 us |
  | 40 | 1.7 us | 179 us | 6.7 us | 4.7 us |
  | 100 | 5.3 us | 1,443 us | 30.1 us | 9.3 us |

  At 200 columns and `pca=3`, `e2_pca.py` measured 55 s for 8,000 rows (6.9 ms a row) against
  0.24 s for the streaming `pca` on the same rows with the same leading components.
- **How it got here:** this is the earlier finding COV-04, unchanged.
- **A better answer:** a default cadence tied to the memory (for instance a refresh every
  `max(1, n_kish / 50)` learned rows, over which the matrix moves by 2%), or a warm-started
  subspace iteration for the leading `pca` components, which is `O(k^2 q)` a row.
- **Checked:** run (newest build)

<a id="mom-06"></a>
#### MOM-06: lagged correlations carry the classical `O(1/n)` bias uncorrected, differ between `ew_cov` and `ewm_moments`, and `se_` of a lagged term is the independent-rows form

- **Kind:** theory
- **Severity:** Low. The bias is the textbook one and shrinks with the memory; the standard
  error's assumption is stated in the builder.
- **Where:** `ewm_moments` (`kind="standardized"`, a term with a lagged leg, `emit_se=True`);
  `ew_cov` (`lags`, `stats=["lag_corr"]`); `python/rheon/_spec_moments.py:94-103`, `:255-259`.
- **What happens:** `bias=False` corrects orders 2 to 4 of unlagged terms only. A lag-1
  autocorrelation of an AR(1) with coefficient 0.6 reads low by about `(1 + 3 phi) / n`.
  `ew_cov`'s `lag_corr` centres both legs on the running mean and reads lower still. `se_` of
  the autocorrelation is `(1 - r^2) / sqrt(n)`; the sampling sd under serial dependence is
  `sqrt((1 - phi^2) / n)`.
- **Evidence:** `e3_mom.py` and `e8_edge.py` (30 to 40 streams; truth 0.6):

  | half-life (Kish's size) | `ewm_moments` mean (bias in sampling sds) | `ew_cov` `lag_corr` mean | `se_ac1` / sampling sd |
  |---|---|---|---|
  | 10 (29) | 0.517 (-0.58) | 0.481 (-0.87) | 0.89 |
  | 50 (144) | 0.583 (-0.26) | 0.573 (-0.43) | 0.81 |
  | 500 (1,443) | 0.599 (-0.08) | not run | 0.82 |

  On white noise both centre at about `-1/n` and `se_` matches the sampling sd (1.00 to 1.01).
- **A better answer:** state in both builders that lagged readings are biased toward zero by
  about `(1 + 3 r) / n`; for `se_` of a lagged standardized term use Bartlett's formula from the
  lags already kept, or say that the field is for testing zero autocorrelation only.
- **Checked:** run (newest build)

<a id="mom-07"></a>
#### MOM-07: standardized skewness and kurtosis read low by 0.2 to 0.9 sampling sds at short memories on skewed data, and their `se_` reads 67% to 78% of the sampling sd on a lognormal column

- **Kind:** theory
- **Severity:** Low. A property of ratio estimators at 30 to 150 effective rows; nothing in the
  builder says so, and "unbiased for orders 2 to 4" may be read as covering the ratio.
- **Where:** `ewm_moments`, `kind="standardized"`; `python/rheon/_spec_moments.py:94-99`.
- **What happens:** the central moments are corrected; their ratio is not unbiased, and under
  exponential weights the normal-law exactness of the equal-weight kurtosis does not carry over.
- **Evidence:** `e3_mom.py` (default `bias`; mean over 40 streams, thinned past warm-up):

  | law | half-life | skew: truth, mean (bias / sd) | kurtosis: truth, mean (bias / sd) | `se_kurt` / sd |
  |---|---|---|---|---|
  | normal | 10 | 0, -0.005 (-0.01) | 3, 2.850 (-0.22) | 1.01 |
  | gamma(4) | 10 | 1, 0.812 (-0.41) | 4.5, 3.72 (-0.46) | 0.94 |
  | gamma(4) | 50 | 1, 0.938 (-0.22) | 4.5, 4.22 (-0.21) | 0.76 |
  | lognormal(0.5) | 10 | 1.75, 1.26 (-0.76) | 8.90, 5.45 (-0.88) | 0.94 |
  | lognormal(0.5) | 50 | 1.75, 1.55 (-0.39) | 8.90, 7.05 (-0.47) | 0.67 |

  `var` is unbiased in every case (bias under 0.1 sd) and `se_var` is 0.83 to 1.04 of the
  sampling sd on normal and gamma columns, 0.72 to 0.87 on the lognormal.
- **A better answer:** one sentence in the builder: standardized terms are ratios, biased toward
  the normal's values at short memories, with the sizes above; `se_` needs moments of twice the
  order and reads low on heavy tails.
- **Checked:** run (newest build)

<a id="mom-08"></a>
#### MOM-08: binned mutual information reads 5% to 7% under the continuous value at strong dependence, which is 3 to 8 sampling sds on long streams

- **Kind:** theory
- **Severity:** Low. It is the discretisation loss of 16 quantile bins, a lower bound by
  construction; the builder calls the measure "binned" but gives no size.
- **Where:** `dependence`, `measures=["mi_mm"]` (default), `bins` default 16.
- **Evidence:** `e6_dep.py` (Gaussian pair, defaults, 30 streams, row 19,999): correlation 0.3:
  0.0454 against 0.0472 (sd 0.0019); 0.6: 0.2116 against 0.2231 (sd 0.0038, 3 sds); 0.9: 0.7720
  against 0.8304 (sd 0.0070, 8 sds). At independence the mean is 0.0001 (sd 0.0005), so the
  Miller-Madow correction is centred; the first served row is 1,280.
- **A better answer:** state the loss in the builder with these three numbers, so a reader does
  not compare the field with `-0.5 ln(1 - r^2)`.
- **Checked:** run (newest build)

### Earlier findings rechecked (MOM)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| COV-01 | fixed | run (`e10_misc.py`, newest) | Under the default diagonal target, multiplying one column by 1e4 leaves `shrinkage`, `corr`, `partial_corr` and `mahal` unchanged to 6 digits for `ledoit_wolf` and `oas`. Under `shrinkage_target="identity"` they move (`corr` 0.325 to 0.0006), as the builder says they will. |
| COV-02 | fixed | run (`e6_dep.py`, newest) | Default `mi_mm` on independent columns: mean 0.0001 to 0.0007; plug-in `mi` at half-life 500 reads 0.079. |
| COV-04 | stands | run (`t1.py`, newest) | See [MOM-05](#mom-05). |
| SHR-01 | fixed | run (`e4_shr.py`, newest) | The library's diagonal-target Ledoit-Wolf intensity equals the off-diagonal form computed in numpy to 6 digits in 7 cases (equal weights, decay with unequal weights at Kish's size). The identity-target intensity equals scikit-learn's `LedoitWolf` to 6 digits. The remaining point of that entry holds and is documented: correlation error with shrinkage against none is 1.66 times at 2 columns, 1.06 to 1.26 at 5, 0.85 to 0.88 at 20 (half-life 20, 120 draws). |
| SHR-02 | not rechecked | | |
| COV-03, COV-05 | not rechecked | | |
| FAC-01 to FAC-07 | not applicable to these files | read | They concern the regression diagnostics' overlap factor, not the models of this area. |

### Checked and found sound (MOM)

- `ew_cov` `var` is unbiased under decay at half-lives 5, 20 and 60 (mean 0.997 to 1.008 of the truth; `e1_bias.py`).
- `ew_cov` `partial_corr`, `mahal`, `loglik` and `var` equal numpy's weighted forms to 10 digits (`e8_edge.py`, part A).
- `ew_cov` with a constant column, an exactly collinear column and a column frozen for 3,000 rows: no NaN, no infinity; `corr` with the constant column is null, `partial_corr` of the collinear triple is exactly plus or minus 1, `mahal` stays below 10 (`e8_edge.py`, part C). `loglik` with a zero-variance column is finite but depends on `precision_prior` and on how long the column has been still (42.8 against 49.7 at priors 0.01 and 1e-8).
- Identity-target `ledoit_wolf` equals scikit-learn's `LedoitWolf.shrinkage_` to 6 digits; `oas` differs from scikit-learn's by design, as the module header states (0.156 against 0.172 at 5 columns and 60 rows) (`e4_shr.py`).
- Streaming `pca` (`svd`, 3 components kept of 50 and 200 columns with full-rank noise) matches the exact components of `ew_cov`: variances within 0.2% to 3%, angles to the true loadings equal or smaller (`e2_pca.py`, cases B, C, D); on Gaussian tied spectra the gate stays shut at 20 to 1,000 columns (`e10_misc.py`, `e11_pcatail.py`).
- `ewm_moments` `var` and its `se_` on normal and gamma columns; white-noise autocorrelation and its `se_` (`e3_mom.py`).
- `marginal`: `beta` and `corr` equal numpy's weighted least squares to 9 digits with a column at 1e6 and spread 1e-4; `t_stat` under the null has sd 0.96 to 1.06 on independent rows (half-lives 20, 250, none; lognormal weights); on AR(1) rows with coefficient 0.9 the plain `t_stat` has sd 3.2 while `t_stat_serial` with 20 Bartlett lags has sd 0.98 and rejects 4.0% at the 5% level (`e9_marg.py`).
- `dependence` rank measures on a 500-row window equal scipy's `spearmanr`, `kendalltau` and `chatterjeexi` to 10 digits (`e6_dep.py`, part D).

### Leads not confirmed (MOM)

- [MOM-01](#mom-01)'s mechanism is argued from the test's assumptions and from how the false-opening rate grows with width and tail weight; the part played by the kurtosis factor (pooled over directions that include a Gaussian factor) was not isolated. A run with the factor's critical value printed per row would settle it.
- Whether `ccipca` and `oja` share [MOM-01](#mom-01) and [MOM-04](#mom-04) was not run.
- The lead that default `pca` withholds every row on a stream with no dominant component is confirmed for Gaussian rows (0% written, which is the right answer for directions; the variances are withheld too, see [MOM-04](#mom-04)) and reversed for heavy-tailed rows ([MOM-01](#mom-01)).
- `ew_cov` `lag_corr` reads lower than `ewm_moments`' lagged term on the same law ([MOM-06](#mom-06)); which centring causes the difference was not derived.
- `marginal`'s `t_stat` on a t(3) target had sd 1.135 in one stream of 400 features; one draw of the target, not a calibration. Repeating over targets would settle it.
- SHR-02 (bins sized from the unweighted size under a `weight` column), `ew_cov` under `window_size`, and the window operators were not run.

<a id="area-arm"></a>
## Time-series models (ARM)

### Coverage (ARM)

Read: `crates/rheon-core/src/sarima/est.rs` (the header, the start's fit and its gate at lines 55-110
and 1139-1320, the unobserved slot at 662-678, the list of the running gate), the headers of
`dynamic_factor.rs`, `dynamic_factor/start.rs` and `dynamic_factor/em.rs`, the builders' docstrings
of `ar`, `sarima`, `vector_ar`, `dynamic_factor` and `spectral`, the model pages of `ar`, `sarima`
and `vector_ar`, and the commit history of the seven files. The rest of `ar.rs`, `vector_ar.rs`,
`spectral.rs`, `sarima.rs` and the filter, smoother and start code of `dynamic_factor` were not read
line by line.

Ran, under the newest build: `sarima` on sixteen ordinary streams by three seeds against
statsmodels `SARIMAX` (`sar1.py`), the gate's cost, the constant feature, decay and the clock
(`sar2.py`, `sar3.py`), a seasonal model and null targets (`sar4.py`, `sar5.py`); `dynamic_factor`
against a Kalman filter at the true parameters written in numpy and against statsmodels
`DynamicFactorMQ` (`df1.py` to `df5.py`); `vector_ar`'s Granger tests on 400 null streams by
nineteen settings (`var1.py`); `ar` against `AutoReg`, `spectral` against `scipy.signal.periodogram`
and `ar` on a session clock (`misc1.py`). The `sarima` withholding cases were rerun under the builds
of 2026-12-11, 2026-12-13 and 2.2.0 (`sar_since.py`).

Not covered: `stl` and `mstl` (the window operators and `stl_ring.rs`) were not run or read;
`spectral`'s Lomb-Scargle method, its window and its new rounding counters; `vector_ar`'s impulse
responses, variance decompositions and order selection; forecasts past one step; saved states;
`dynamic_factor` with more than two factors, `factor_order` above 1, the smoother, missing series;
per-row cost was read off single runs only, not timed to the standard of repeated minimum CPU time.

### How this area got here (ARM)

`ar` (2026-11-22, plan entry 486), `spectral` (2026-11-22, plan entry 491), `vector_ar`
(2026-11-24, plan entry 495), `stl` (2026-11-24, plan entry 490) and `sarima` (2026-11-24, plan
entry 487) arrived within three days. `ar` and `vector_ar` are exponentially weighted least squares
on lags the model keeps, held to statsmodels to rounding, and have changed little since: their
outputs were right wherever this review looked.

`sarima` is where decisions accumulated. Its estimator started (commit `c7d0d9d74`) as a buffered
start "gated on Kish's count and an accepted fit", then a recursive prediction error step. The
start's gate then grew one condition at a time: the standard-error bound, renamed `max_se` on
2026-11-29 (`d04008a72`); on 2026-12-01 (plan entry 584, `894e3fd7c`, `15e5fd929`) the retry
schedule, the buffer kept under `max_state_bytes`, the standardized standard error of a regressor
with a constant's read at its root mean square, and the cut of a one-coefficient factor within two
standard errors of the unit circle; on 2026-12-02 (`690045569`) the likelihood-ratio test of each
autoregressive and moving-average factor pair at a level of 0.001 spent over the tries; on
2026-12-17 (plan entries 767, 785) decay with the same gate read again before every report, and
the invertibility cut whatever the transforms; on 2026-12-22 (plan entry 786, `6a7694134`) the step
moved to the parameters' own coordinates. Each condition answers a failure the records describe
with a measurement (a start opened at 19 rows that ended 0.3 from the reference, a cancelling pair
that passed the standard errors, collinear regressors). Their sum is a gate that asks whether every
**parameter** is pinned down, where the output a user reads is the **prediction**, which is pinned
down far earlier and stays pinned down where the parameters never are. On ordinary streams the gate
withholds for a thousand rows or for ever ([ARM-02](#arm-02), [ARM-03](#arm-03), [ARM-05](#arm-05)), and once a fit is accepted it
is as good as statsmodels' (median 0.05 to 0.35 of a standard error in every case run here).

`dynamic_factor` is four days old (2026-12-19, plan entry 811, `3e067062e`). Its filter at given
parameters is exact. Its estimated mode carries two decisions made on small experiments recorded in
its headers: the start is accepted on a likelihood-ratio test against independent series, and the
intercept is each series' running mean rather than a coefficient fitted with the loadings. Both
were measured on factors of moderate persistence (its Rust and Python tests simulate a first-lag
coefficient of 0.6). With a persistent factor their combination gives
the worst output found in this area ([ARM-01](#arm-01)).

### Findings (ARM)

<a id="arm-01"></a>
#### ARM-01: `dynamic_factor` at its defaults loses a persistent factor: loadings collapse, variances inflate, one-step error up to 4.7 times the reachable one

- **Kind:** theory, implementation, accumulated decision
- **Severity:** High. A default (`fit_intercept` on) gives materially wrong predictions and
  parameters on the data the model is for (level-like common factors), with nothing withheld and no
  reason reported.
- **Where:** `crates/rheon-core/src/dynamic_factor/em.rs:19-42` (the intercept as the series' mean,
  the loading from `c_i = Y_i,f − μ_i ρ_i S_f` over the uncentred `S_ff`, the statistics kept "under
  the parameters it was filtered at") and `dynamic_factor/start.rs:33-39, 57-60` (the start's test
  and its first try); builder `rheon.spec.dynamic_factor`, default `fit_intercept=True`.
- **What happens:** eight series load on one AR(1) factor with coefficient `phi`, unit
  idiosyncratic variance, true means 0. The start is accepted at row 8 or 16 in every run (its test is
  against independent series, which co-moving series pass at once), when a factor with `phi = 0.98`
  has barely moved, so the series' means of those rows are the factor's level times the loadings.
  From there the intercept is the running mean of each series, which for a persistent factor
  wanders for thousands of rows, while each row's factor moments stay in the statistics as they
  were filtered at the mean of that moment. The fitted loadings fall to 10 to 50% of the truth and
  the idiosyncratic variances rise to 5 to 30 times the truth; with small loadings and large
  variances the filter's gain is small, the filtered factor is small, and the next M-step reads
  small loadings again: the collapsed state the module's own header names as a fixed point. In one
  of two seeds it had not recovered at 40,000 rows, and a half-life of 2,000 rows does not free it. The exact step of the
  recursion that first tips it was not isolated; that the intercept is the cause is shown by the
  same streams with `fit_intercept=False`, which reach the reference in every run.
- **Evidence:** `df4.py`, `df3.py`, `df5.py`, `df2.py` (newest build; 6,000 rows, mean squared
  one-step error of rows 3,000 on, divided by that of the Kalman filter at the true parameters;
  the two references also estimate the means: "truth + means" is the true loadings, variances and
  transition with the first half's sample means, and statsmodels `DynamicFactorMQ` with
  `standardize=True` fitted by EM on the first half and filtered on the second):

  | `phi` | seeds | rheon default | rheon `fit_intercept=False` | truth + means | `DynamicFactorMQ` |
  |---|---|---|---|---|---|
  | 0.7 | 3 | 1.000 to 1.001 | 1.000 | | 1.000 |
  | 0.95 | 4 | 1.003, 1.010, 1.019, 1.075 | 1.000 | 1.000 to 1.002 | 1.000 to 1.003 |
  | 0.98 | 4 | 1.068, 1.290, 1.326, 2.488 | 1.000 | 1.000 to 1.002 | 1.000 to 1.003 |
  | 0.99 | 4 | 1.363, 1.596, 2.778, 4.658 | 1.000 | 1.000 to 1.002 | 1.000 to 1.003 |

  (The default column is `df4.py`'s four seeds; the `fit_intercept=False` column is `df3.py`'s
  three seeds, whose `DynamicFactorMQ` was run unstandardized and is the 0.7 row's reference.)

  Fitted parameters at the last row, `phi = 0.98`, first seed: loadings 0.07 to 0.18 where the
  truth is 0.52 to 1.41; `sigma2` 2.8 to 14.6 where the truth is 1. The parameters are already off
  where the predictions still look fine: at `phi = 0.9` (8,000 rows, three seeds) the mean fitted
  `sigma2` is 1.09, 1.15 and 1.24 and the loadings 88 to 95% of the truth, against 0.99 to 1.00 and
  99.8 to 100.5% with `fit_intercept=False`; at `phi = 0.7`, 1.006 to 1.021. At 40,000 rows and
  `phi = 0.98` one seed ends with loadings at 11% of the truth and an error ratio of 2.70 over the
  last quarter, the other at 67% and 1.016. With `half_life=2000` the first seed's ratio by quarter
  of an 8,000-row stream is 2.99, 3.29, 3.32, 2.86 (`df2.py`).
- **How it got here:** the header of `em.rs` records why the intercept is not fitted jointly with
  the loadings: the joint regression on `[1, f_t]` "lets a persistent factor carry a level that the
  intercepts offset", measured as a common component 5.5 times its size from the truth. The mean
  was taken instead, citing `DynamicFactorMQ`'s standardization. But that reference removes one
  fixed mean computed over the whole sample before any E-step; here the mean moves at every row
  under statistics that are never revisited, and the start that seeds them opens at 16 rows because
  its only test is against independence. A repair of one failure of a persistent factor produced
  another for the same kind of factor, and nothing in the suite can see it: the Rust tests
  (`dynamic_factor/tests.rs:28-42`) and the Python test (`tests/test_dynamic_factor.py:28-40`) both
  simulate factors with a first-lag coefficient of 0.6, where this review also found the model
  sound.
- **Since:** the newest build only; the model is not in 2.2.0.
- **A better answer:** the two references show that plain sample means suffice when the E-step and
  the mean agree. Options, in order of cost: (1) hold the means fixed between refreshes
  instead of moving them at every row, and at a refresh restart the statistics from the buffer or
  discount them, so that no row's factor moments were taken at a mean the M-step no longer uses;
  (2) do not open the start until the buffer spans several of
  the factor's own correlation times, which the start's VAR fit already measures (`1/(1 − root)`
  rows), and hold the means fixed at the buffer's until Kish's count has grown by a multiple of
  that; (3) put the mean in the state with a diffuse start, which the collapsed filter can carry
  as one more state per factor direction. Whatever is chosen, add an oracle on `phi = 0.98` with
  nonzero means, and report a reason while the loadings' share of each series' variance is falling
  toward zero.
- **Checked:** run (newest build)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-arm-01). The entry's numbers reproduce with a factor of unit innovation variance and vanish with one of unit unconditional variance, so the finding is bounded to strong factors (a yield curve, prices, activity indices). The error is 1.1 to 4.2 times the reachable one. On `main` only, in no release.

<a id="arm-02"></a>
#### ARM-02: `sarima`'s start gate tests the parameters, not the forecast, and withholds every row of ordinary streams whose forecast is well determined

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults an output is withheld for the whole stream (white noise as
  ARMA(1,1), an AR(1) as ARMA(2,1)) or for the first 1,200 to 2,800 rows (a weak ARMA(1,1)).
- **Where:** `crates/rheon-core/src/sarima/est.rs:1193-1320` (`fit`: the standard-error bound at
  1255-1262 and 1280-1282, the pair test at 1294-1312), `est.rs:1157-1165` (the level 0.001 over
  the tries); builder default `max_se=0.1`.
- **What happens:** a start is accepted only when every ARMA coefficient's standard error is at
  most 0.1 in absolute terms and, for a model with both an autoregressive and a moving-average
  factor, the likelihood-ratio statistic against the model with one of each removed passes χ²₂ at
  0.001/(j(j+1)) (15.2 at the first try, more later). The second condition is a test that the
  orders the user wrote are **necessary**; whenever a smaller model fits as well, it can never
  pass, and the gate reports `not_identified` or `on_bound` for ever. The first needs
  as many rows as bring the largest standard error under 0.1: for `(phi, theta) = (0.5, −0.3)`
  about 1,200 to 1,700 (statsmodels' standard errors of 0.044 to 0.054 at 6,000 rows, scaled),
  met at the retry of row 1,850 or 2,775. Yet an ARMA forecast
  does not depend on where along a cancelling ridge the parameters sit, and at the moment the gate
  refuses, it has just fitted the reduced model and found it as good.
- **Evidence:** `sar1.py` (newest build, 6,000 rows, three seeds, innovation variance 1, no decay):

  | stream, fitted as | rows served | first served row | reason on the rest |
  |---|---|---|---|
  | white noise, `(1,0,1)` | 0%, 0%, 0% | never | `not_identified` 61 to 74%, `on_bound` 26 to 39% |
  | white noise, `(2,0,2)` | 0%, 91%, 0% | never, 548, never | the same two |
  | AR(1) 0.5, `(2,0,1)` | 0%, 0%, 0% | never | `not_identified` |
  | ARMA(0.2, 0.1), `(1,0,1)` | 79%, 69%, 79% | 1,233, 1,850, 1,233 | `not_identified` |
  | ARMA(0.5, −0.3), `(1,0,1)` | 69%, 54%, 69% | 1,850, 2,775, 1,850 | `not_identified` |
  | ARMA(0.6, 0.4), `(1,0,1)` | 97 to 98% | 108 to 162 | |
  | white noise, `(1,0,0)` or `(0,0,1)` | 97.7% | 140 | |

  What the withheld rows would have scored (`sar2.py`, part a): statsmodels `SARIMAX` fitted on the
  first `n` rows and run with those parameters on the next 2,000, eight seeds. White noise as
  `(1,0,1)`: mean squared error over that of predicting 0 is 1.006 (worst 1.021) from 300 rows and
  1.001 (worst 1.005) from 1,000. ARMA(0.5, −0.3): 0.993 of the innovation variance from 300 rows
  (worst 1.061, sampling noise of the 2,000 rows included). AR(1) as `(2,0,1)`: 1.002 from 300.
  The rows rheon does serve after its gate opens score the same (0.98 to 1.03). The gate is not
  idle at small counts: white noise as `(2,0,2)` fitted on 100 rows scored 2.3 times (worst 10.6),
  and 1.03 (worst 1.20) even from 1,000, so some protection is needed; but it is a protection of
  the forecast that is needed, and the reduced model's forecast is in hand. The second row of the
  table shows the gate is also not a consistent classifier: one seed of white noise passes it by
  chance at row 548 and is then served for ever (without decay the gate is read once), with an
  error of 0.987, no worse than any other.

  Cost while withheld (single runs, same script): 17 to 35 µs a row for white noise as `(1,0,1)`
  and 122 to 128 for `(2,0,2)`, against 1.5 to 3 µs once started, because the start is refitted on
  the whole buffer each time half of it has turned over.
- **How it got here:** the bound on standard errors (2026-11-24 to 11-29) was the first gate. A
  cancelling pair passed it "where the fit lands near the unit circle", so the pair test was added
  (2026-12-02), at a level spent over the tries "so retrying cannot make a pair the rows do not
  support pass in the end". That closed the case the records measured and made permanent
  withholding the designed outcome for every over-specified model. Under the rule the owner set that no
  row count may answer an early-data problem the gate is a standard error and not a count; an
  absolute 0.1 on each coefficient then decides alone how long a weak model waits.
- **Since:** the build of 2026-12-11 (`sar_since.py`: identical counts under the builds of
  2026-12-11, 2026-12-13, 2.2.0 and the newest).
- **A better answer:** gate on the forecast. (1) When the pair test fails, serve the reduced
  model's forecast (it is the same model on the ridge) and report the reason beside it, as other
  models here report `above_max_error_inflation` only when the prediction itself is loose. (2)
  Replace the absolute bound on each coefficient by a bound on the forecast's excess variance from
  estimation, `ψᵀ R⁻¹ ψ / n` relative to `σ²` (the quantity `max_error_inflation` already bounds
  for the least-squares models), which is finite along a ridge when `R` is regularized toward the
  reduced model. (3) Keep the invertibility and bound cuts as they are: they protect the filter.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0, newest)
- **The lead's note:** Also filed as [DEC-01](CROSS-CUTTING.md#dec-01); counted once, here. The second run: [confirmed](VERIFICATION.md#v-arm-02). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: white noise fitted as (1,0,1) and an AR(1) of 0.7 fitted as (2,0,1) are withheld on all 6,000 rows in three seeds of three; the AR(1) fitted as (1,0,0) is served from row 62 to 93; identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="arm-03"></a>
#### ARM-03: the documented way to give `sarima` a mean never starts for a persistent series, and without it the forecast is 2 to 37% worse than `ar`'s

- **Kind:** implementation, accumulated decision
- **Severity:** High. A stationary series with a level and an autoregressive coefficient of 0.9 or
  more, fitted as the docstring advises, has every row withheld (0 of 40,000 and 0 of 60,000).
- **Where:** `crates/rheon-core/src/sarima/est.rs:1246-1262` (a constant regressor's standard error
  read at its root mean square over the innovations' spread, against `max_se`),
  `est.rs:2174-2207` (the start's buffer capped by `max_state_bytes`, default 256 KiB); the
  docstring's advice at `python/rheon/_spec_sarima.py:46-49`.
- **What happens:** `fit_intercept` has no effect on `sarima` (it follows `SARIMAX(trend="n")`),
  and the docstring says to add a column of ones. The gate then asks that the mean be known to 0.1
  of an innovation's standard deviation. The mean of an AR(1) has standard error
  `σ / ((1 − phi) √n)`, so the gate needs `n ≥ (10 / (1 − phi))²` rows: 400 at `phi = 0.5`, 2,500
  at 0.8, 10,000 at 0.9, 40,000 at 0.95. The buffer the start fits on holds at most
  `262144 / (9 · 3)` ≈ 9,700 rows with one regressor, (the documented 9 bytes times `2 + k` a
  buffered row), so from `phi ≈ 0.9` the bound can never be
  met and the start is retried on the same number of rows for ever. The forecast needs none of
  this: the mean's error enters the one-step forecast times `(1 − phi)`, which is why `ar` serves
  the same series from row 7.
- **Evidence:** `sar2.py`, part b (newest build; `y = 10 + AR(1)`, innovation variance 1):

  | `phi` | rows | `sarima (1,0,0)` + ones: served, first row | `sarima (1,0,0)`, no mean: first row, MSE | `ar(lags=1)`: first row, MSE |
  |---|---|---|---|---|
  | 0.5 | 6,000 | 86%, 822 | 1,598, 1.316 | 7, 0.999 |
  | 0.8 | 20,000 | 79%, 4,163 | 2,397, 1.090 | 7, 0.988 |
  | 0.9 | 40,000 | 0%, never | 2,397, 1.040 | 7, 0.993 |
  | 0.95 | 60,000 | 0%, never | 2,397, 1.017 | 7, 0.996 |

  Without the constant the series is first withheld `on_bound` for 1,600 to 2,400 rows and then
  served by the no-mean fit, whose coefficient is `E[y_t y_{t−1}] / E[y²]`, near 0.993 for
  `phi = 0.5`: its error is the closed form `E[y²] (1 − phi*²) = 1.33`, as measured (1.31 to 1.37
  over three seeds in `sar1.py`). So the gate's two-standard-error cut does not keep the unit-root
  reading from being served; it delays it. An ARMA(0.6, 0.4) with a level and the constant feature
  first serves at row 1,065 to 1,598 against 108 to 162 without a level (`sar1.py`, case F3).
- **How it got here:** the estimator took `trend="n"` from its reference on 2026-11-24 and left the
  mean to a regressor. The regressors' standardized standard error was added on 2026-12-01 to catch
  collinear regressors, and so that "a constant's coefficient is checked too" a constant's spread
  was defined as its root mean square. The buffer's cap came from the rule that state stays
  bounded. No run of the three together on a persistent series was found in the records read.
- **Since:** the build of 2026-12-11 (`sar_since.py`: 0 of 20,000 rows at `phi = 0.9` in all four
  builds run).
- **A better answer:** fit the mean when `d = D = 0` and `fit_intercept` is on (the default
  everywhere else in the library, and `statsmodels.tsa.arima.model.ARIMA`'s default), by the
  concentrated mean in the start and one more coordinate in the step; exempt it from `max_se` or
  bound its contribution to the forecast, `(1 − Σphi)·se(μ)`, instead of `se(μ)`. Until then the
  docstring should say that the constant feature will not start for `phi` near 0.9 and above.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0, newest); the row counts derived
- **The lead's note:** The second run: [confirmed, smaller](VERIFICATION.md#v-arm-03). "Never" holds from an autoregressive coefficient of about 0.92. At 0.9 all eight seeds of the second run did start, between rows 9,368 and 33,578 of 40,000. In the released 2.2.0.

<a id="arm-04"></a>
#### ARM-04: null targets bias `sarima`'s moving-average coefficient toward zero and inflate `sigma2`

- **Kind:** theory, implementation
- **Severity:** Medium. A realistic edge (10% of rows missing) moves `theta` by 2.3 standard errors
  and `sigma2` by 5, and the gap does not shrink with rows.
- **Where:** `crates/rheon-core/src/sarima/est.rs:662-678` (`keep_unobserved`: an unobserved slot
  keeps `z_t = ẑ_t`, `e_t = 0`), and the step and `sigma2` average that weigh the row after a gap
  like any other.
- **What happens:** the conditional recursion fills a missing slot with its forecast and an
  innovation of 0. The next observed row's error then has variance `σ²(1 + ψ₁²)` and is correlated
  with the gradient through the missing innovation, but it enters the step and the running
  `sigma2` at full weight as if it were a clean innovation. For an autoregression the estimating
  equation stays unbiased; for a moving-average term it does not.
- **Evidence:** `sar5.py` (newest build; ARMA(0.6, 0.4), 4,000 rows, six seeds, targets set null at
  random; statsmodels `SARIMAX.fit` on the same series, whose Kalman filter treats a missing value
  exactly):

  | nulls | rheon `phi`, `theta`, `sigma2` | statsmodels | gap of `theta` in standard errors, by seed | gap of `sigma2` |
  |---|---|---|---|---|
  | 10% | 0.603, 0.343, 1.124 | 0.601, 0.392, 0.999 | −1.8, −2.4, −2.4, −3.6, −2.0, −1.7 | +5.3 se |
  | 30% | 0.597, 0.289, 1.370 | 0.601, 0.394, 0.996 | −2.4, −2.9, −4.9, −3.6, −2.5, −4.3 | +13 se |

  With no nulls the same model ends within 0.1 to 0.35 of a standard error (`sar1.py`). The
  `sigma2` reported is the mean squared one-step error over observed rows, which with gaps is not
  the innovation variance the name and the documented order (`SARIMAX.param_names`) promise.
- **Since:** not checked on older builds.
- **A better answer:** weigh an observed row by the inverse of its forecast variance relative to
  `σ²` (1 after an observed slot, `1 + ψ₁² + …` after a run of unobserved ones, available from the
  ψ-weights of the current polynomials), in the step and in `sigma2`; or run the start and the
  step on the innovations of the exact filter the `params=` mode already has. Add an oracle with
  nulls against `SARIMAX.fit`; the present parity claims are for complete series.
- **Checked:** run (newest build)

<a id="arm-05"></a>
#### ARM-05: on a numeric clock `sarima`'s default `spacing` of 1.0 silently serves nothing, and names the wrong reason

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. An ordinary configuration (a clock in seconds, one row a minute) withholds
  every row with `not_converged`; nothing points at `spacing`.
- **Where:** `python/rheon/_spec_sarima.py:85-91` (default `None`: 1.0 on numeric clocks, required
  on temporal ones); `crates/rheon-core/src/sarima.rs:62, 1063` (a row takes slot
  `round(pos + d_clock / spacing)`).
- **What happens:** with rows 60 clock units apart every row lands 60 slots after the last, 59 of
  them unobserved. No lag of the model ever meets an observed slot, the start's likelihood is flat
  and its fit reports `not_converged` for ever; with `d = 1` every row reads `below_warm_rows`.
  `ar` on the same frame counts lags in learned rows and serves 99.8%. A temporal clock refuses a
  missing `spacing`; a numeric one, which in this library is as often seconds or nanoseconds as a
  row index, guesses 1.
- **Evidence:** `sar3.py` (newest build; ARMA(0.6, 0.4), 6,000 rows at `t = 60·i`, `clock="t"`,
  `gap_cap=3600`): `(1,0,1)` served 0%, reasons `not_converged` 5,996; `(1,0,0)` 0%; `(0,1,1)` 0%,
  `below_warm_rows` 6,000; with `spacing=60` 97.3% served and the same fit as on a row clock
  (0.588, 0.430, 1.025). The same under a half-life of 30,000.
- **How it got here:** `spacing` came with the model on 2026-11-24, when the clock was thought of
  as a slot index; the rule that a clock given needs its `gap_cap` (which this call obeys) made
  explicit clocks the norm, and the default was not revisited.
- **Since:** the build of 2026-12-11 (`sar_since.py`).
- **A better answer:** require `spacing` whenever `clock=` is given, as on a temporal clock; or
  report a reason of its own (`below_warm_rows` with a message, or a warning at the first chunk)
  when the share of observed slots is below, say, a half.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0, newest)

<a id="arm-06"></a>
#### ARM-06: under a decay `sarima`'s absolute `max_se` cannot be met at short half-lives, so a decayed fit of a weak model is withheld for ever

- **Kind:** accumulated decision
- **Severity:** Medium. A plausible setting (a half-life of 100 to 500 rows on an ARMA(1,1) with
  moderate coefficients) serves 0 to 51% of 12,000 rows.
- **Where:** `crates/rheon-core/src/sarima/est.rs:1865-1945` (`Run::gate`, read before every
  report under a decay) with the default `max_se=0.1`.
- **What happens:** a standard error is `sqrt(var / Kish)`, and under a half-life `h` Kish's count
  stops near `2.9 h`. A model that needs 1,200 to 1,700 equal rows to bring its standard errors
  under 0.1 ([ARM-02](#arm-02)) can therefore not pass at `h` below roughly 400 to 600, whatever the length of
  the stream. The decay is
  offered exactly for series whose dynamics drift, where short memories are the point.
- **Evidence:** `sar2.py`, part c (newest build, 12,000 rows, `(1,0,1)`):

  | series | `half_life` 100 | 250 | 500 | 1,000 | 2,000 |
  |---|---|---|---|---|---|
  | ARMA(0.6, 0.4) | 97.9% served | 98.2% | 98.3% | 98.3% | |
  | ARMA(0.5, −0.3) | 0% | 0% | 51% | 72% | 86% |
  | ARMA(0.2, 0.1) | 0% | 2.5% | 77% | 91% | 91% |

  All withheld rows read `not_identified`. The served rows' error is 1.00 to 1.01 of the
  innovation variance in every cell.
- **How it got here:** decay was added on 2026-12-17 (plan entry 767) with "the same gate read
  before every report", to answer two measured failures (rows after a 12-half-life gap, and a
  series turning to white noise). The bound it reuses was sized for a count that only grows.
- **Since:** the newest build; 2.2.0 and earlier refuse a half-life on `sarima`.
- **A better answer:** as in [ARM-02](#arm-02), bound the forecast's excess variance at Kish's count rather
  than each coefficient's standard error; a decayed fit of 300 effective rows has a forecast within
  about 1% of the best, which is what the served cells above show.
- **Checked:** run (newest build)

<a id="arm-07"></a>
#### ARM-07: on a session clock `ar` can never serve a lag as long as a session, and withholds `max(lags)` rows of every session

- **Kind:** accumulated decision
- **Severity:** Low. Documented behaviour of each part; the combination is silent and the reason
  (`below_warm_rows`) does not say that it will never end.
- **Where:** `crates/rheon-core/src/ar.rs:1247` (`clear_lags` on a gap past `gap_cap` or a session
  change); builder `lags`, `gap_cap`, `spacing`.
- **What happens:** lags count learned rows and the lag buffer is emptied at every gap past
  `gap_cap`. With sessions of 390 rows, `lags=[1, 2, 390]` (the same minute of the previous
  session) never fills; `lags=60` loses the first 60 rows of each session. `spacing` does not
  help: calendar slots put the overnight gap between a row and its lag of 390 slots.
- **Evidence:** `misc1.py` (newest build; 40 sessions of 390 rows 60 s apart with overnight gaps,
  `gap_cap=3600`): `lags=5` served 98.6%; `lags=60` served 83.8% (2,400 rows `below_warm_rows`);
  `lags=[1,2,390]` served 0 of 15,600; with `gap_cap=1e9` 97.4%, at the price of decaying across
  every night in full.
- **A better answer:** let a lag buffer survive a break as an option (lags in learned rows are
  already indifferent to the clock), or withhold only the lags that cross the break by refitting
  on the lags available, and say in the reason when the buffer cannot fill within a session.
- **Checked:** run (newest build)

### Earlier findings rechecked (ARM)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| TS-02 | stands as it stood (fixed in part) | read | `select` is `None` by default; `"aicc"` is offered and the model page advises it under a decay; plain `"aic"` still uses the large-sample form at Kish's count. Not rerun. |
| CAP-04 | fixed | run | `vector_ar(lags=10**6)` is refused in 1 ms with the byte count in the message, and `lags` past 1,048,576 by its own limit (`misc1.py`); the build of 2026-12-13 took 17 ms for the same refusal (`cap.py`), consistent with the lag buffer having been reserved before the check then and not now. The source was not read. |
| TS-01, TS-03, TS-04, TS-05 | not applicable here | | These are `kalman` and `holt`, outside this area's files. |

### Checked and found sound (ARM)

- `ar` without decay equals statsmodels `AutoReg(trend="c")` to 7e-16 on the coefficient; near a
  unit root its mean over 200 streams of 200 rows is 0.9281 at 0.95 and 0.9666 at 0.99, the
  least-squares bias Kendall's formula gives (0.9307, 0.9701), a property of the estimator and not
  a defect (`misc1.py`).
- `sarima`, once started and with no nulls, ends within 0.35 of a statsmodels standard error on
  every coefficient in all sixteen cases by three seeds, including `(0,1,1)`, a regressor, and
  `(1,0,0)(0,1,1,24)` on a series with a level and a daily cycle (gaps −0.07, 0.16, 0.35 se);
  served rows score the innovation variance (`sar1.py`, `sar4.py`).
- `vector_ar`'s Granger tests on 400 pairs of independent AR(1) series (800 tests a cell, standard
  error 0.008 at 5%): rejection at the 5% level is 0.037 to 0.051 without decay, at `lam` 0.99 and
  0.95 and a half-life of 20; 0.028 to 0.050 under lognormal and 0/1 weights; 0.035 to 0.044 under
  GARCH(0.10, 0.85) errors and 0.046 to 0.059 under t₃ errors; 0.019 to 0.031 at four lags and
  `lam=0.95` (conservative, as the model page says); every `causality_kind` within 0.040 to 0.061.
  With both series at `phi = 0.98` it reads 0.10 to 0.11 at rows 199 and 499 and 0.056 at row
  1,999: the classical test's known oversize beside a near unit root, shared with statsmodels, which
  the page's statement that the test "holds its nominal size" does not mention (`var1.py`).
- `spectral` (`method="dft"`, no decay) equals `scipy.signal.periodogram` (boxcar) to 5e-4 at three
  periods in both scalings, with and without `detrend`, the difference being the one row the
  pre-row output has not read; under a half-life of 200 a sine of amplitude 3 reads 4.487 against
  `A²/2 = 4.5` (`misc1.py`).
- `dynamic_factor` at given `params` equals a numpy Kalman filter to 2e-15 on every prediction
  (`df1.py`).
- `dynamic_factor` estimated, with `phi ≤ 0.7`: one-step error 1.0000 to 1.0023 of the
  true-parameter filter's over the second half, with t₃ noise, a weak factor, two factors and a
  half-life of 1,000; multiplying the series by units from 1e-4 to 1e4 changes neither the start
  row nor the relative error; a level of up to 1e5 on every series moves the predictions by under
  1e-4 (`df1.py`, `df2.py`). With `fit_intercept=False` it holds 1.000 at every persistence tried,
  0.0 to 0.99 (`df3.py`, `df5.py`).
- The lead that `dynamic_factor`'s scale equivariance was open: it holds for units; see the level
  lead below for where it stops.

### Leads not confirmed (ARM)

- `dynamic_factor` and large levels: a level of 1e6 on unit-variance series moves predictions by
  0.01, and at 1e8 every row is withheld `not_identified` (`df2.py`); with mixed units and one
  series at level 1e6 and spread 1e-3 one of two seeds never started (`df1.py`, case b). This looks
  like the start's Gram formed before centring; the code was not read to confirm, and levels of
  1e8 standard deviations are rare (a timestamp, an identifier).
- `dynamic_factor` on independent series is withheld for ever by the start's test against
  independence (8,000 of 8,000 rows, 52 to 75 µs a row against 4), and with one factor fitted to
  two-factor data it serves at 1.21 to 1.23 of the two-factor filter's error. Both are the
  model's design; whether a user is better served by the means alone (the independent model's
  forecast) in the first case was not pursued.
- `sarima` on a clock whose steps are lognormal around one slot served the same rows with an
  error of 1.061 against 1.019 on the row clock (`sar3.py`): the slot rounding at work, by design;
  whether half-slot jitter is handled as the docstring says was not tested further.
- `sarima`'s seasonal models beyond one case, forecasts past one step, weights, and saved states
  across the estimator's change of 2026-12-22 were not run.
- `stl`, `mstl`, Lomb-Scargle, and `vector_ar`'s impulse responses and order selection were not
  checked at all.
- The per-row costs quoted are single runs on a shared machine and are indicative only.

<a id="area-chg"></a>
## Change points, regimes and drift detectors (CHG)

### Coverage (CHG)

Read: `docs/models/regimes.md` (the `seqtest`, `corrchange`, `bocpd` and `hmm` sections), the
builders' docstrings of `bocpd` and `hmm`, the drift section of `docs/DIAGNOSTICS.md`, the head of
`crates/rheon-core/src/bocpd.rs` (module notes, warm-up rule), the seeding and outline of
`crates/rheon-core/src/hmm.rs` (about 150 of 5,523 lines read closely, the rest by function list),
the module notes of `hmm/switching.rs`, and the diff statistics of the area since 2026-12-13
(2,530 lines added, 1,565 of them the new switching regression).

Ran, under the newest build unless stated: `bocpd` against a direct numpy implementation of the
run-length recursion; `bocpd` on null streams (Gaussian, Student t, AR(1), GARCH) and on a planted
shift, with and without `robust_beta`; `hmm` frozen at given parameters against a numpy forward
filter; `hmm` learning from its default start against the filter at the true parameters, against
a start at the truth and against a batch EM start on the same held rows, at three half-lives, with
rescaled weights and rescaled features; the four rate-carrying drift detectors on null streams of
200,000 rows through `ewridge`; `corrchange` (`"sequential"` and `"monitor"`) and `seqtest` on
null streams. Six earlier scripts were rerun under the build of 2026-12-13 and the newest.

Not covered: `breaks.rs` (`emit_breaks`, `cusum_sq`), `clock_drift.rs`, `health.rs` and
`health_ks.rs`, `corrchange` `kind="window"` and the clock-span forms, the tree detectors'
`drift.rs`, `hmm` with `tvtp_coef`, smoothing, `"tied"`, `"diag"`, `"spherical"` and the factor
form at 13 or more features, the new switching regression against statsmodels, per-row cost and
its scaling (no timing was taken), and saved states. The 2.2.0 build and the three oldest builds
were not used, so no "since" is given below except where an earlier script was rerun.

### How this area got here (CHG)

`hmm` arrived on 2026-09-06 (commit `b11c23767`) as a Gaussian forward filter whose states are
seeded the way `kmeans` seeds its centres: hold `warm_rows` rows (default 1,000), find centres,
and replay the held rows into the nearest centre by hard assignment. Everything added to `hmm`
since then worked on the other end of the stream's life: stabilized forgetting towards a pooled
covariance so that a returning regime is recognised, the Huber-clipped shared scale, a factor form
for wide states, conjugate priors, smoothers on a row lag and on a clock span, and on 2026-12-19
(commit `e3fe98712`, plan entry 806) a Markov-switching regression. That last addition seeds its
regimes by batch EM on the held rows; the Gaussian path beside it still seeds by hard nearest
centre in raw feature units and gives the transition matrix no start at all. The result
([CHG-01](#chg-01), [CHG-02](#chg-02)) is that the long-run machinery is sound, since a start at the truth stays at the
truth and matches the oracle filter to three decimals, but the default start can leave the fit
at chance for 100,000 rows, and at `half_life=inf` the 1/t gain never brings it back.

The output convention is the second inheritance. The rule that a row's output is made before the
row's target is learned was applied to a model with no target: `state` and `predicted_state<j>`
do not read the row's own features, and `filtered_state<j>` is the row before's ([CHG-03](#chg-03)). The
prior weights (`transition_prior`, `prior_rows`, `means_weight`) are counts in absolute weight,
where `bocpd` next to it measures its priors in rows of mean stream weight ([CHG-04](#chg-04)).

`bocpd` matches the textbook recursion to rounding. Its two repairs since the review of 2026-12-11 (a
birth-level prior, and a warm-up set by Kish's size rather than a row count) hold at this commit.
What history has not touched is the emission: independent Gaussian rows within a run. On streams
with mild serial correlation, volatility clustering or tails, `run_mode` re-dates the regime
every 20 to 120 rows ([CHG-05](#chg-05)).

The residual drift detectors were retuned twice in December, after the reviews of 2026-12-11 and 2026-12-13: a capped
Page-Hinkley with a threshold of 8, a CUSUM calibrated to a per-row rate with an autocorrelation
adjustment, and a KSWIN resized for its level. The reruns show those repairs work as described.
Their sum is a default detector (Page-Hinkley) that sits three to four orders of magnitude below
the false-alarm rate the other detectors share, with the power that costs ([CHG-06](#chg-06)).

`corrchange` and `seqtest` held their stated sizes in every null run made here.

### Findings (CHG)

<a id="chg-01"></a>
#### CHG-01: `hmm` seeds its states by hard nearest-centre assignment and its transitions not at all, so regimes that differ in spread stay at chance for 100,000 rows, and at `half_life=inf` an ordinary start never recovers

- **Kind:** theory, accumulated decision
- **Severity:** High. At the defaults, on two volatility regimes (the standard use of a hidden Markov model on returns), `state` is right on 54% of rows where the filter at the true parameters is right on 97%; nothing reports it.
- **Where:** `crates/rheon-core/src/hmm.rs:1888-1927` (the seeding: `seed_centres`, then each held row into its nearest centre at weight `w`); `warm_rows` and `init` in `python/rheon/_spec_regimes.py` (default `max(1_000, n_components)`, `"lloyd"`).
- **What happens:** The start is a k-means partition of the held rows. Where regimes share a mean and differ in covariance, k-means cuts the cloud in half through its middle, and both halves get nearly the same covariance about two shifted means. The held rows teach the transition counts nothing, so the chain starts from the uniform prior. From there the online update uses the filtered joint at the parameters in force; with `half_life=inf` its gain is `1/t`, and the fit moves so slowly that after 100,000 rows the learned stay probabilities are 0.43 to 0.83 against a true 0.99. Where the means do differ the same mechanism leaves a milder gap: learned stay probabilities 0.90 to 0.92 against 0.98 after 100,000 rows. A start at the truth stays at the truth, so the recursion is not at fault; the start is.
- **Evidence:** `hmm_emseed.py`, `hmm_bias.py`, `hmm_bias_hl.py` (two states, two features, six or three seeds, `n_components=2`, `precision_prior=1e-6`, everything else default). Rows 1,000 to 20,000, mean over six seeds (worst seed in brackets):

  | stream | `half_life` | `state` accuracy, default start | EM start on the same 1,000 rows | true parameters | log-likelihood a row: default, EM start, truth |
  |---|---|---|---|---|---|
  | means (0,0) and (1.5,-1), stay 0.98 | inf | 0.874 (0.839) | 0.943 (0.932) | 0.947 | -3.110, -2.997, -2.992 |
  | same | 2,000 | 0.907 (0.892) | 0.945 (0.936) | 0.947 | -3.056, -2.995, -2.992 |
  | equal means, sd 1 against 3, stay 0.99 | inf | 0.537 (0.502) | 0.967 (0.960) | 0.969 | -4.406, -3.939, -3.935 |
  | same | 2,000 | 0.612 (0.516) | 0.968 (0.964) | 0.969 | -4.292, -3.938, -3.935 |

  The "EM start" is 100 Baum-Welch iterations in numpy on the first 1,000 rows, begun from the same kind of k-means labels, and handed to the library as `means`, `covs` and `transition`; the library then learns online as usual. Over 100,000 rows (last quarter, `hmm_bias.py`): equal-means stream at `half_life=inf`, default start 0.50 to 0.64 against 0.965; at `half_life=5,000` 0.885 to 0.950; at `half_life=500` 0.961 to 0.962. Started at the truth, every half-life gives 0.965 to 0.969.
- **How it got here:** The seeding dates from the model's first commit (2026-09-06) and follows `kmeans`. Later work added priors and forgetting rules for the long run, and the documentation gained the advice to pass `means` and `covs` where regimes differ only in covariance. On 2026-12-19 the switching regression was added with a batch EM over the held rows as its start (`hmm/switching.rs`, module notes), so the repository now holds the better start and uses it on one of the model's two paths.
- **Since:** not checked on older builds; the seeding code is unchanged since 2026-12-13.
- **A better answer:** Seed the Gaussian path as the regression path is seeded: a bounded number of Baum-Welch iterations over the held rows, started from the k-means labels, giving means, covariances and transition counts together. The held rows are already in memory, so state stays bounded. Failing that, seed the transition counts from the held rows' label sequence and say in the reference page that `half_life=inf` keeps the start's error for the life of the stream.
- **Checked:** run (newest build)
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-chg-01). In the released 2.2.0.

<a id="chg-02"></a>
#### CHG-02: `hmm`'s seeding measures distance in raw feature units, so one uninformative feature in a large unit puts the states at chance

- **Kind:** implementation, accumulated decision
- **Severity:** High. With features in mixed units, which is the ordinary case, a clean two-regime stream (0.966 achievable) is labelled at 0.52; a categorical failure at the defaults.
- **Where:** `crates/rheon-core/src/hmm.rs:1892-1909` (`mw = vec![1.0; d]`; squared Euclidean distance to the centres over unscaled features).
- **What happens:** The centres and the hard assignment both use plain Euclidean distance. A feature whose spread is 1,000 times the others' decides the partition whether or not it carries the regimes. The states then start as two halves of that feature, and as in [CHG-01](#chg-01) the online fit does not find its way back within 20,000 rows at either half-life tried. The Gaussian filter itself is equivariant to units; only the start is not.
- **Evidence:** `hmm_units.py`. Two states, stay 0.98, feature `a` with means 0 and 3 (sd 1), feature `b` pure noise, six seeds, rows 1,000 to 20,000:

  | unit of `b` | `half_life` | `state` accuracy (worst seed) | true parameters |
  |---|---|---|---|
  | 1 | inf | 0.964 (0.963) | 0.966 |
  | 1,000 | inf | 0.521 (0.500) | 0.966 |
  | 1,000 | 2,000 | 0.521 (0.500) | 0.966 |
  | 0.001 | inf | 0.964 (0.963) | 0.966 |
- **How it got here:** The seeding reuses `kmeans`' centre search and passes it unit feature weights. `kmeans` itself has since gained `standardize`, on by default when it fits, which measures distance in units of each feature's spread; `hmm`'s call was not moved with it, and its builder says nothing about feature scale at the start.
- **Since:** not checked on older builds.
- **A better answer:** Standardize the held rows by their pooled spread before the centre search (the seed is the only place units enter), or use the EM start of [CHG-01](#chg-01), whose likelihood is equivariant.
- **Checked:** run (newest build)
- **The lead's note:** The second run: [confirmed, larger](VERIFICATION.md#v-chg-02). Larger than filed: a feature with three times the spread of the one that carries the regimes is enough. The reference package shares part of the weakness (its default start is also a k-means in raw units), so an EM start alone would not repair it; the partition has to be taken in standardized units. In the released 2.2.0.

<a id="chg-03"></a>
#### CHG-03: `state` and `predicted_state<j>` do not read the row's own features, and `filtered_state<j>` is the previous row's, so the regime reported on a row is a forecast, at chance where regimes are short

- **Kind:** accumulated decision
- **Severity:** Medium. The numbers are what the reference page says they are, but the field named `state` is 2 to 28 points less accurate than the filter the same row's features allow, and a live user cannot recover that filter until the next row arrives.
- **Where:** `python/rheon/_spec_regimes.py:215-218`; `docs/OUTPUTS.md:1203-1207`.
- **What happens:** Without a `target`, the features are the observations and nothing on the row is being predicted, so reading the row's own features leaks nothing. The model nonetheless emits `P(s_t | x_1..x_{t-1})` as `predicted_state<j>` and `state`, and row `t-1`'s posterior as `filtered_state<j>`. The filtered regime for row `t` first appears on row `t+1`.
- **Evidence:** `hmm_ref.py` (parameters given and frozen with `params=""`, 20,000 rows, two features). The library equals a numpy forward filter to 2e-9 in every probability and 1.5e-8 in `loglik`, so the arithmetic is right; the accuracies against the simulated regimes are:

  | stay probability | `state` (library) | filter at the row (numpy; equals the library's `filtered_state` of the next row) |
  |---|---|---|
  | 0.98 | 0.949 | 0.967 |
  | 0.90 | 0.826 | 0.906 |
  | 0.60 | 0.568 | 0.845 |
- **How it got here:** The rule that every output is made before the row is learned was written for models with a target. Applied uniformly to a model whose inputs are its observations, it withholds information the row already has.
- **A better answer:** Emit the row's own filtered probabilities and their argmax (computed before the parameters learn the row, so still out-of-sample for the parameters), keep `predicted_state<j>` as the forecast, and name the lagged field for what it is.
- **Checked:** run (newest build)
- **The lead's note:** Also filed as [OUT-10](CROSS-CUTTING.md#out-10); counted once, here.

<a id="chg-04"></a>
#### CHG-04: `hmm`'s fit changes when every weight is multiplied by a constant

- **Kind:** implementation, accumulated decision
- **Severity:** Medium. A plausible non-default setting (a weight column in any unit other than "one per row") moves accuracy by up to 6 points and the log-likelihood by 0.03 to 0.06 a row.
- **Where:** `transition_prior` (default 1.0 per cell), `prior_rows` (default `d`) and `means_weight` in `python/rheon/_spec_regimes.py:124`; the prior counts read at `crates/rheon-core/src/hmm.rs:1371`.
- **What happens:** The Dirichlet pseudo-counts and the covariance prior's weight are added to sums of row weights as they stand. With weights of 0.01 the prior is a hundred times heavier than with weights of 1, and the transition matrix and covariances are pulled to the prior for a hundred times as long.
- **Evidence:** `hmm_learn.py` (default start, eight seeds, 20,000 rows, a constant weight column):

  | stream, `half_life` | `state` accuracy at w=0.01 | w=1 | w=100 | log-likelihood a row at w=0.01, 1, 100 |
  |---|---|---|---|---|
  | means (0,0),(1.5,-1), inf | 0.824 | 0.873 | 0.883 | -3.175, -3.111, -3.097 |
  | same, 2,000 | 0.853 | 0.907 | 0.913 | -3.146, -3.056, -3.048 |
  | means (0,0),(3,-2), 2,000 | 0.972 | 0.975 | 0.975 | -3.071, -3.011, -3.011 |

  `bocpd` on the same test is invariant: constant weights of 1 and 10 give the same mean `p_change` (0.00597) and the same `run_mode` (`misc.py`), because its priors are in rows of mean stream weight.
- **How it got here:** Each prior was added with a default "in rows", when rows and weights were the same thing in the tests beside it.
- **A better answer:** Measure the three prior weights in rows of mean stream weight, as `bocpd` does, or state in the builder that they are in the weight column's unit.
- **Checked:** run (newest build)
- **The lead's note:** Also filed as [RUL-01](CROSS-CUTTING.md#rul-01) and [OUT-11](CROSS-CUTTING.md#out-11); counted once, here.

<a id="chg-05"></a>
#### CHG-05: `bocpd`'s `run_mode` re-dates the regime every 20 to 120 rows on streams with serial correlation, volatility clustering or heavy tails, and `robust_beta` does not help it

- **Kind:** theory
- **Severity:** Medium. The recursion is exact for its model (independent Gaussian rows within a run); on realistic unchanged streams the regime age it reports is short-lived noise, and the reference pages state no condition.
- **Where:** `crates/rheon-core/src/bocpd.rs` (the emissions); `hazard_rows` default 250; `robust_beta` default none.
- **What happens:** A stretch of same-signed rows from an AR(1), a volatility burst from a GARCH process, or one row from a heavy tail is better explained by "a new run began" than by the current run's Student predictive. `p_change` (mass at run length 0 or 1) mostly stays low, but the most likely run length jumps to the new run. `robust_beta` tempers single rows, so it clears `p_change` on heavy tails but leaves `run_mode` restarting as often or more.
- **Evidence:** `bocpd_null.py` (one feature, defaults, 30 seeds of 10,000 rows with no change; a "restart" is a row where `run_mode` falls by more than 10) and `misc.py`:

  | null stream | restarts per 10,000 rows (min to max) | rows with `p_change > 0.5` | at `hazard_rows=1000` |
  |---|---|---|---|
  | Gaussian, independent | 5.4 (1 to 10) | 0.8 | 1.7 |
  | AR(1), 0.3 | 82 (42 to 243) | 0.5 | 29 |
  | AR(1), 0.9 | 547 (430 to 634) | 5.8 | 509 |
  | GARCH(1,1), 0.07 and 0.90 | 208 (123 to 291) | 1.8 | 128 |
  | Student t, 5 d.f. | 89 (45 to 155) | 38 | 52 |
  | Student t, 3 d.f. | 197 (129 to 237) | 91 | 139 |

  On unit-variance t(5) rows, `robust_beta=0.05` gives 149 restarts and `0.1` gives 86 (none: 85), with `p_change > 0.5` on no row; a planted shift of 2 sd is still dated within 5 rows in 11 of 12 runs at a median delay of 4 rows.
- **A better answer:** State the condition where the model is introduced (independent rows within a regime), with a table like the one above, and point serially correlated inputs to residuals of a fitted model. An autoregressive emission (the conjugate regression on the row before) keeps the recursion exact and removes the AR case. Dating a regime from the run-length posterior's mass rather than its mode (for example the shortest run length holding 0.5 of the mass, held for some rows) would be steadier than `run_mode` on all six streams.
- **Checked:** run (newest build); the absence of a stated condition was checked by search of the model's reference section, its builder docstring and the hazard how-to for "autocorrel" and "serial".

<a id="chg-06"></a>
#### CHG-06: the default drift detector sits three to four orders of magnitude below the false-alarm rate the other detectors share, and misses a doubled residual spread at a short half-life

- **Kind:** accumulated decision
- **Severity:** Medium. `emit_drift=True` with nothing else set uses Page-Hinkley at `drift_delta=0.5`, `cap=4`, `drift_threshold=8`; it never fired on 800,000 healthy Gaussian rows and caught a doubled spread in 3% of runs at `half_life=50`, where the other detectors, at their defaults, caught 28% and 98%.
- **Where:** `crates/rheon-polars/src/spec/drift.rs` (the default kind and its threshold); `docs/DIAGNOSTICS.md`, the drift table.
- **What happens:** The shared `false_alarm_rate` is 1e-4 a row for CUSUM and KSWIN. Page-Hinkley's default threshold is kept at 8.0, which the reference page itself puts near 4e-8 a row on Gaussian residuals, so that Student t(3) residuals stay near 1e-5. The price is paid on every stream, heavy-tailed or not.
- **Evidence:** `drift_null.py` (an `ewridge` of two features, `half_life` inf and 500, two seeds of 200,000 rows) and the rerun `delay_lib.py` (60 runs a cell, a step after at least 2,000 healthy rows, 8 half-lives to catch it):

  | flags per 200,000 healthy rows | Page-Hinkley | CUSUM | ADWIN | KSWIN |
  |---|---|---|---|---|
  | Gaussian | 0 | 16 to 25 | 0 | 6 to 19 |
  | Student t(3) | 1 to 5 | 184 to 231 | 0 | 7 to 11 |
  | AR(1) 0.3 | 0 | 7 to 14 | 0 | 10 to 18 |
  | GARCH(1,1) 0.07, 0.90 | 79 to 89 | 135 to 196 | 51 to 64 | 234 to 247 |

  | caught (median delay in rows) | Page-Hinkley | CUSUM | KSWIN |
  |---|---|---|---|
  | sd x2, half-life 50 | 0.03 (16) | 0.28 (11) | 0.98 (64) |
  | sd x2, half-life 200 | 0.67 (24) | 0.80 (28) | 0.97 (73) |
  | mean +1 sd, half-life 200 | 0.03 (26) | 1.00 (13) | 0.65 (92) |
  | mean +2 sd, half-life 50 | 0.48 (11) | 1.00 (6) | 1.00 (43) |

  The Gaussian, t(3) and AR rows agree with the reference page's own table. The GARCH row is not in it: under volatility clustering every detector flags, Page-Hinkley at about 4e-4 a row, ten thousand times its Gaussian rate. That is arguably a true report of a moving residual scale, but a user of a detector described as "near 1e-5 a row on heavy tails" will read those flags as breaks in the fit.
- **How it got here:** The review of 2026-12-11 found the threshold of 20 had almost no power; the repair capped the score at 4 and lowered the threshold to 8. Its update of 2026-12-13 found the 8 was a constant whatever `drift_delta`; the repair derived it from `(delta, cap)` and added the shared `false_alarm_rate`, at which Page-Hinkley's threshold would be 3.93. The default was then kept at 8.0 for the t(3) case. Each step was reasoned; together they leave the default detector the weakest of the four and off the scale the others are calibrated to.
- **Since:** the build of 2026-12-13 gives the same Page-Hinkley column (`delay_lib.py` rerun; the CUSUM and KSWIN columns changed with their retuning).
- **A better answer:** Put the default on the shared scale (`false_alarm_rate=1e-4`, threshold 3.93) and let the cap carry the heavy-tail protection it was added for, or make CUSUM, which is now calibrated and adjusted for autocorrelation, the default kind. Add a volatility-clustering row to the reference table.
- **Checked:** run (newest build; `delay_lib.py`, `far_lib.py` and `ph_delta_lib.py` also under the build of 2026-12-13)

<a id="chg-07"></a>
#### CHG-07: at a constant weight of 0.1 `bocpd` serves its first row one row late

- **Kind:** implementation
- **Severity:** Low. One row, once per group.
- **Where:** `crates/rheon-core/src/bocpd.rs:407-408` (`kish = v1 / v2 * v1`, then `(kish - 1) * 0.25 >= 2`).
- **What happens:** Nine rows of weight 0.1 have a Kish size of exactly 9, but `0.9 / 0.09 * 0.9` rounds below 9 in floating point, so the test for "nine rows" fails and a tenth row is held.
- **Evidence:** `misc.py`: first served row 9 at weights 1 and 10, row 10 at weight 0.1.
- **A better answer:** Compare `v1 * v1 >= 9 * v2` with a relative tolerance of a few ulps, which is exact for equal weights.
- **Checked:** run (newest build)
- **The lead's note:** Also filed as [DEC-08](CROSS-CUTTING.md#dec-08); counted once, here.

### Earlier findings rechecked (CHG)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| REG-01 | fixed | run (`reg01_stairs.py`, builds of 2026-12-13 and newest, identical output) | a 4 sd shift is found within 100 rows at every level from 0 to 1,000 |
| REG-02 | fixed | run (`reg02_ph.py`, both builds, identical output) | at half-life 50 the default now catches sd x3 in 0.675 of runs and mean +4 sd in 1.000, where the script's column for the earlier entry reads 0.000 and 0.517; see [CHG-06](#chg-06) for what remains |
| REG-03 | fixed in part | run (`far_lib.py`, `drift_null.py`) | CUSUM and KSWIN now sit at or under 1e-4 a row on Gaussian rows; Page-Hinkley's default is far below it ([CHG-06](#chg-06)) |
| DRF-01 | fixed | run (`ph_delta_lib.py`: 261 flags per 500,000 rows at `drift_delta=0.1` on 2026-12-13, 0 in the newest build) | the threshold now follows `drift_delta` and `cap` |
| DRF-02 | fixed for autocorrelation; stands for tails, now stated | run (`far_lib.py`: CUSUM at AR(1) 0.3, 165 to 181 flags per 100,000 rows on 2026-12-13, 3.4 to 4.4 in the newest build; t(3) 111 to 115) | `autocorr_adjust` is on by default; the reference table gives the t(3) figure |
| DRF-03 | stands, now stated | run (`delay_lib.py`: mean +1 sd caught 0.00 to 0.03) and read | the reference page now gives the 1.18 sd floor |
| DRF-04 | not rechecked | | |
| DRF-06 | fixed | run (`delay_lib.py`: sd x2 caught 0.30 to 0.47 on 2026-12-13, 0.97 to 0.98 in the newest build) | the median delay rose from about 30 to 64 to 73 rows with the larger window |
| SEQ-01 | not rechecked by run | read (reference page: both sides now clamp symmetrically) | `"sequential"` on four null streams flagged 0.037 to 0.056 of cycles here, none near-collinear |
| SEQ-02, SEQ-03 | not rechecked | | |
| HSP-01, HSP-03 | not rechecked | | outside the files read here |
| BRK-01 to BRK-05 | not rechecked | | `breaks.rs` was not covered |

### Checked and found sound (CHG)

- `bocpd` with given priors and `prune_below=0` equals a direct numpy run-length recursion on 900 rows with a level shift and a spread shift: `p_change` to 3e-14, `run_mean` to 6e-11, `loglik` to 4e-13, `run_mode` on every row (`bocpd_ref_run.py`). This also confirms `p_change` is the mass on run lengths 0 and 1 after the row. At the default `prune_below=1e-6` the same stream differs by at most 6e-4 in `p_change`, 0.31 rows in `run_mean` and 0.005 in `loglik`, with `run_mode` unchanged.
- `bocpd`'s prior scale taken from the first nine rows does not drive its false restarts on Gaussian rows: 5.4 a 10,000 rows from the nine-row prior against 5.8 with the true variance given (`bocpd_null.py`).
- `bocpd` is invariant to a constant rescaling of the weights, apart from [CHG-07](#chg-07) (`misc.py`).
- `hmm` frozen at given parameters equals a numpy forward filter to 2e-9 at three stay probabilities (`hmm_ref.py`).
- `hmm` started at the true parameters and left to learn stays there over 100,000 rows at half-lives of 500, 5,000 and inf: last-quarter accuracy within 0.005 of the oracle filter, learned stay probabilities within 0.02 of the truth (`hmm_bias.py`, `hmm_bias_hl.py`). At `half_life=inf` the learned stay probabilities read 0.962 to 0.980 against 0.98, a small downward drift not pursued.
- `corrchange` at `alpha=0.05`, `window_rows=500`: `"sequential"` flagged 0.037 to 0.056 of null cycles and `"monitor"` 0.027 to 0.046 of null spans on Gaussian, t(5), independent GARCH and common-volatility pairs (40 seeds of 6,000 rows each; `misc.py`).
- `seqtest`: 11 of 400 fair streams of 4,000 rows ever passed `ln 20` on the positive side, and 12 of 400 passed `ln 40` on either side, both inside the 5% bound (`misc.py`).
- The drift detectors' Gaussian, t(3) and AR(1) false-alarm counts agree with the reference page's table (`drift_null.py`).

### Leads not confirmed (CHG)

- The new switching regression (`hmm` with a `target`) was not run against statsmodels' `MarkovRegression`; a comparison of filtered probabilities at given parameters, and of the batch EM start against statsmodels' fit, would settle whether the 1,565 new lines compute what they state.
- `hmm` at `half_life=inf` from the default start on the mean-shift streams keeps learned stay probabilities near 0.90 to 0.92 against 0.98 after 100,000 rows. This was attributed to the 1/t gain from a poor start (a finite half-life removes it); whether the filtered-joint update also has a slow or biased direction of its own at `half_life=inf` was not separated. A run of 1,000,000 rows from both starts would settle it.
- Label stability: whether the two states exchange meaning over a long stream was not measured (the script's column for it was mis-indexed and its numbers are not used).
- `hmm` with three or more states, where k-means seeding can also merge two regimes into one centre, was not run.
- Per-row cost of `bocpd` under the default pruning on a stationary stream (the module notes give up to 7,036 live runs by 20,000 rows) was not timed.
- The drift detectors' behaviour on irregular clocks (the reference page reports CUSUM's rows to false alarm falling from 469 to 79 under exponential steps) was not rerun.

<a id="area-inf"></a>
## Inference: standard errors, intervals and tests (INF)

### Coverage (INF)

Read: `crates/rheon-core/src/sandwich.rs` (the module account, `Cover`, the update and
covariance entry points, about a quarter of the file), `crates/rheon-polars/src/checks.rs`
(the module account and the sandwich's call site), `crates/rheon-core/src/conformal.rs`
(the module account and the state, lines 1-140), `python/rheon/polars/_eval_compare.py` (the
`giacomini_white` notes and its p-value, the reference-distribution rules of
`diebold_mariano` and `clark_west`), the shared-keyword table in `python/rheon/spec.py`,
`docs/DIAGNOSTICS.md` (the reference table). Not read: `specification.rs`, `audit.rs`,
`scores.rs`, `influence.rs`, `conformal_variants.rs`, `normalized_conformal.rs`,
`hac_kernel.rs`, `gw_metrics.rs` beyond its function list.

Run, all under the newest build unless said: standard errors against the sampling spread of
the coefficient over 600 replicate streams (`se_cov.py`: `ewridge` and `rls`, classical,
`hc0`, `hac`; iid, unequal weights, heteroskedastic, heavy-tailed and autocorrelated noise;
no decay and half-lives of 100 and 300); the first row a robust standard error is served
(`hc0_onset.py`, also under the builds of 2026-12-11, 2026-12-13 and 2.2.0; `quick.py`); the default
conformal band's coverage by stretch of the stream over 500 streams (`conf_cov.py`: Gaussian,
t(3), GARCH(1,1) and a variance shift, levels 0.5, 0.9, 0.99); the size of
`diebold_mariano`, `giacomini_white` and `clark_west` over 1,000 null streams
(`eval_size.py`) and `giacomini_white`'s power (`gw_power.py`, also under the builds of
2026-12-11, 2026-12-13 and 2.2.0); the null distributions of the specification and break
statistics over 300 streams (`spec_size.py`); robust standard errors beside a ridge
(`ridge_se.py`, newest build and the build of 2026-12-13).

Not covered: `emit_se_eta` on `glm`, `emit_se_coef` on `ar`, `vector_ar` and `kalman`,
`emit_se` on the moments, `conformal_symmetric=False`, `emit_conformal_p`, conformal under
`embargo` or `label_clock`, the tree models' `leaf_interval_kind="conformal"`, `audit`,
`emit_influence`, `mean_seqtest` and `seqtest`, `interval_metrics`, clock-based HAC
(`robust_se_span`, `hac_kernel`, `horizon_rows`), `se_coef_hc2` and `cluster`, every cost
measurement (the per-row cost of `emit_breaks` and `emit_white` was not timed here).

### How this area got here (INF)

The uncertainty outputs were added one at a time beside the fits and then repaired against
each other. The diagnostics that keep their own memory date from the plan's entry 221; on
2026-10-09 (commit `9d8fcec64`, plan entry 232 (1)) they were made to fold a row only once the
fit is "ready", and beside a fit that forgets, only once the stream is 95% settled on the
fit's memory. The measurement recorded for that gate is `rls`'s warm-up on a target at a
level of 5,000, whose prior drags the first residuals by thousands of noise standard
deviations. The gate was applied to every model and every diagnostic. Plan entry 622 (state
schema 73) then separated the robust sandwich's bread, which folds every learned row, from its
meat, which folds only rows from readiness and is rescaled by the share of squared weight it
saw. The standard errors that result are right once served ([INF-02](#inf-02)'s evidence shows ratios of
0.98 to 1.04 to the sampling spread), but the wait is 4.32 half-lives of the fit whatever
the model, and nothing at all without decay.

The forecast-comparison tests were written as Python loops, moved into the core on 2026-12-11
(plan entry 664), and repaired on 2026-12-13 (commit `30893e573`) after the review of 2026-12-11: `diebold_mariano` and `clark_west` took a fixed-b reference at positive lags,
and `giacomini_white(horizon=h)` took `2h` lags by default where it had kept 0. The
`giacomini_white` statistic kept its long-run variance about zero rather than about the mean,
which is harmless at 0 lags and decisive at `2h`: the repair of an over-rejecting test
produced one that cannot reject on short samples ([INF-01](#inf-01)).

The conformal band is one multiplier of the residual scale per level, started at the Gaussian
quantile and stepped at a fixed rate of 0.05 (plan entries 147, 342 and 368 changed what the
step is weighed by, the delay rule and the move from a tracked radius to a multiplier). Its
guarantee is of long-run coverage only, and the fixed rate makes the time it takes to reach a
level grow as the level approaches 1 ([INF-03](#inf-03)).

The sum today: the classical and robust standard errors of `ewridge` and `rls` are sound
where served; the robust forms and the specification statistics are withheld for long
stretches under decay; one default of a comparison test is a categorical failure; the 0.99
band is not a 0.99 band for the first thousands of rows on heavy tails.

### Findings (INF)

<a id="inf-01"></a>
#### INF-01: `giacomini_white` at a declared horizon cannot reject on short samples: its statistic is bounded near `n / (lags + 1)` because the long-run variance is taken about zero, and the default is `lags = 2 * horizon`

- **Kind:** theory, accumulated decision
- **Severity:** High. At the default lags, a test with `horizon=20` on 250 rows rejects on
  none of 500 streams whose loss gap `diebold_mariano` detects 98% of the time; a categorical
  failure of a default.
- **Where:** `python/rheon/polars/_eval_compare.py:1338-1343` (the statistic and its
  reference), `:1523` (chi-square p-value), default `lags=None` meaning `2 * horizon` when
  `horizon > 1`; the sums are in `crates/rheon-core/src/gw_metrics.rs`.
- **What happens:** the statistic is `S' V^-1 S` with `S = sum Z_t` and
  `V = sum_l k_l sum_t (Z_t Z_{t-l}' + Z_{t-l} Z_t')`, the products not centred. Write
  `Z_t = mu + e_t`. Then `V` is about `n * omega + n * (L + 1) * mu^2` (the Bartlett weights
  sum to `L + 1` over both sides) and the scalar statistic is
  `n mu^2 / (omega + (L + 1) mu^2)`, which rises to `n / (L + 1)` and no further however
  large the gap. With `q = 2` instruments the 5% value is 5.99 and the 1% value 9.21. At
  `n = 250`, `horizon = 20` the default `L = 40` gives a ceiling of 6.1; at `horizon = 12`,
  10.0. Below the ceiling the same term costs power: to reach 5.99 the centred statistic must
  reach `5.99 / (1 - 5.99 (L + 1) / n)`.
- **Evidence:** `gw_power.py` (500 streams per cell; `h`-step overlapping errors, expected
  squared-loss gap `gap`; `diebold_mariano` at `lags = 2h`, fixed-b, beside it):

  | n | horizon | gap | `diebold_mariano` rejects at 5% | `giacomini_white` at 5% | at 1% | largest statistic | `n/(L+1)` |
  |---|---|---|---|---|---|---|---|
  | 250 | 20 | 0 | 0.066 | 0.000 | 0.000 | 4.81 | 6.10 |
  | 250 | 20 | 2 | 0.452 | 0.000 | 0.000 | 5.35 | 6.10 |
  | 250 | 20 | 50 | 0.984 | 0.000 | 0.000 | 5.86 | 6.10 |
  | 250 | 12 | 2 | 0.676 | 0.166 | 0.000 | 8.75 | 10.00 |
  | 250 | 12 | 50 | 1.000 | 0.876 | 0.002 | 9.23 | 10.00 |
  | 250 | 5 | 0.5 | 0.348 | 0.182 | 0.044 | 14.39 | 22.73 |
  | 1000 | 20 | 0.5 | 0.346 | 0.192 | 0.030 | 12.47 | 24.39 |

  Under the null (`eval_size.py`, 1,000 streams) the default rejects 0.000 at `n = 250`,
  `h = 20`, 0.036 at `h = 5`, and 0.033 at `n = 1000`, `h = 20`; with the lag rule the
  docstring recommends (`lags = 21` at `n = 250`) it rejects 0.013 to 0.016 at a nominal 5%
  even at `horizon = 1`.
- **How it got here:** until 2026-12-13 `horizon` left `lags` at 0, and the test rejected a
  true null on most streams (the build of 2026-12-11 rejects 0.722 at 5% in the first row of
  the table: the earlier finding PY-01). Commit `30893e573` set the default to `2 * horizon`.
  The uncentred variance, written when 0 lags was the default, was kept; its ceiling was not
  measured. The docstring's remaining caution is in the other direction ("large bandwidth
  ratios still over-reject").
- **Since:** the build of 2026-12-13; the same in 2.2.0 and the newest build.
- **A better answer:** centre the scores before the lag products (subtract the weighted mean
  of `Z` from each term, as the loss-differential test beside it does), which removes the
  ceiling and is equally valid under the null; and read the centred Wald form against a
  fixed-b reference when `lags > 0`, as `diebold_mariano` now does. Until then, refuse or
  warn when `n / (lags + 1)` is below the 1% value of `chi2(q)`.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0 and the newest), derived.
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-inf-01). Centring alone is not the repair: the centred statistic read against chi-squared rejects a true null at 12% to 16% at 250 rows, so it needs the fixed-b reference too, as the entry says. In the released 2.2.0.

<a id="inf-02"></a>
#### INF-02: robust standard errors and the specification statistics are withheld for the first 4.3 half-lives of every group, and never served to a group shorter than that; without decay they start at once

- **Kind:** accumulated decision
- **Severity:** Medium. Outputs a user asked for are null for most or all of a short group
  under an ordinary half-life, while the classical `se_coef` served in their place covers
  78% at a nominal 95% on heteroskedastic noise; the gate is documented in the how-to pages.
- **Where:** `crates/rheon-polars/src/checks.rs:10-17` (the rule), `:1605-1666` (the
  sandwich's call site, `ready`); `crates/rheon-core/src/sandwich.rs:582-625` (`Cover`).
  Keywords `emit_robust_se`, `emit_specification`, `emit_white`, `emit_arch_lm`,
  `emit_breaks`, `emit_influence`, `emit_tails`, `emit_calibration` under any finite
  `half_life`.
- **What happens:** a diagnostic folds a row only once the stream is 95% settled on the
  fit's memory, `log2(20) = 4.32` half-lives. The wait reads the fit's half-life, not the
  diagnostic's own (`robust_se_half_life` does not move it) and not the fit's readiness: the
  fit itself predicts from row 8 and serves `se_coef` from row 6. With `half_life=inf` there
  is no wait, so the rule is discontinuous: a half-life of 100,000 rows withholds everything
  on a stream of any practical length, no decay withholds nothing.
- **Evidence:** `hc0_onset.py`, one stream of 30,000 rows, two features, first row served:

  | `half_life` | first `pred` | first `se_coef` | first `se_coef_hc0` |
  |---|---|---|---|
  | inf | 7 | 6 | 7 |
  | 1000 | 8 | 6 | 4,323 |
  | 300 | 8 | 6 | 1,298 |
  | 100 | 8 | 6 | 434 |
  | 30 | 8 | 6 | 131 |

  The same rows for `rls` and `huber`, and with `robust_se_half_life` set to 300, 3,000 or
  inf. `quick.py`, 50 groups of 400 rows: at `half_life=100` no row of any group carries
  `se_coef_hc0` or `breusch_pagan`; at 100,000 none; at 50, 45%; at inf, 98%.
  What is withheld is usable. `se_cov.py`, 600 streams, heteroskedastic noise
  (`sd = 1.5 |x1|`), slope of `x1`: without decay `se_coef_hc0` at rows 30, 60, 120 and 300
  is 1.15, 1.09, 1.04 and 1.03 times the sampling spread and covers 0.930 to 0.962 at a
  nominal 0.95; the classical `se_coef`, the only standard error a decayed fit shows on those
  rows, is 0.62 to 0.65 times the spread and covers 0.757 to 0.805. Once served under decay
  the robust form is right (rows 600 and 1,199 at a half-life of 100: 1.04 and 1.01).
- **How it got here:** plan entry 232 (1), 2026-10-09, after `rls`'s prior bias on a target
  at a level of 5,000 held Jarque and Bera's statistic past its 5% value on 81% of rows. The
  cause there is `rls`'s absolute prior (a separate defect of that model), and the cure was
  applied to every model and every diagnostic. Plan entry 622 then made the sandwich's bread
  fold every row and rescaled the meat by the share it saw, which removes the reason to wait
  for the meat on a fit whose first served residuals are clean.
- **Since:** the build of 2026-12-11 at least (the same first rows there, in the build of
  2026-12-13 and in 2.2.0).
- **A better answer:** start each diagnostic at the fit's own readiness (the gate that already
  decides the first `pred`), and keep the settle wait only for models whose first residuals
  carry a prior (`rls` with a `delta` that matters, a seeded `coef_prior`). Failing that,
  measure the wait in the diagnostic's own Kish size (enough rows for the statistic) rather
  than in the fit's half-lives, so that a long half-life does not mean no output, and say in
  `withheld_reason` or a notice that a diagnostic is waiting.
- **Checked:** run (newest build, 2.2.0, builds of 2026-12-13 and 2026-12-11), read.
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-inf-02).

<a id="inf-03"></a>
#### INF-03: the conformal band at a tail level reaches its level only after thousands of rows on heavy-tailed residuals, and under-covers on the first 100 rows on Gaussian ones

- **Kind:** theory, accumulated decision
- **Severity:** Medium. A band asked for at 0.99 misses 1.5 to 3.6 times as often as stated
  over the first 1,500 rows of a t(3) stream at the defaults; the documented guarantee is of
  long-run coverage and holds.
- **Where:** `crates/rheon-core/src/conformal.rs:9-13` (the recursion), `:54-58` (the start);
  keyword `conformal`, default `conformal_rate` 0.05.
- **What happens:** the multiplier starts at the Gaussian quantile and moves by
  `0.05 * (1 - alpha)` up on a miss and `0.05 * alpha` down on a cover. Linearised, its error
  decays with a time constant of `1 / (rate * g)` rows, `g` the density of the scaled score at
  the quantile. For Gaussian residuals at 0.99, `g = 0.0289` and the constant is 692 rows; for
  t(3) the density at its 0.99 quantile, in units of its standard deviation, is 0.0083
  and the constant about 2,400 rows; at 0.999 on Gaussian residuals it is about 5,600 rows.
  The start is too narrow in two cases: early rows, where the scale is itself estimated from
  few residuals so the ratio is heavier-tailed than a normal, and any heavy-tailed stream.
  After a change of scale the same constant governs the recovery.
- **Evidence:** `conf_cov.py`, 500 streams of 3,000 rows, `ewridge` with one feature,
  `conformal=[0.5, 0.9, 0.99]`, no decay (a half-life of 200 gives the same to the third
  decimal). Coverage of the 0.99 band, with its distance from 0.99 in binomial standard
  errors:

  | noise | rows 0-100 | 100-500 | 500-1,500 | 1,600-3,000 |
  |---|---|---|---|---|
  | Gaussian | 0.9818 (-17.8) | 0.9902 | 0.9904 | 0.9901 |
  | t(3) | 0.9638 (-57) | 0.9800 (-45) | 0.9852 (-34) | 0.9880 (-17) |
  | GARCH(1,1) | 0.9809 (-20) | 0.9863 (-17) | 0.9888 (-8) | 0.9897 (-3) |

  The 0.9 band: 0.890 on rows 0-100 (-7 standard errors) on Gaussian and GARCH noise, at
  level after. The 0.5 band on t(3): 0.535 on rows 0-100 (+15), at level after. After the
  noise's standard deviation doubles at row 1,500, the next 100 rows cover 0.872 at 0.99 and
  0.735 at 0.9 without decay, 0.907 and 0.778 at a half-life of 200. Late mean widths are
  within 1% of the oracle's on Gaussian noise.
- **How it got here:** the fixed unit-free rate of 0.05 was chosen with the move to a
  multiplier (plan entry 368) and the delay rule (plan entry 342) scales it down further;
  neither scales it with the level. The tests hold the recursion to a replay of itself and to
  long-run coverage, so a slow approach at a tail level passes.
- **Since:** not checked on the older builds.
- **A better answer:** make the approach level-free by dividing the step by the gain the
  module already computes (`gauss_gain`, `g(alpha)`), capped for stability, so that the time
  constant is `1 / rate` rows at every level; and start from the empirical quantile of the
  first scaled scores (the ring `emit_conformal_p` keeps would serve) or from a Student-t
  quantile at the scale's Kish size instead of the normal's. Either keeps the long-run
  guarantee, which needs only a bounded step.
- **Checked:** run (newest build), derived (the time constants).
- **The lead's note:** Also filed as [TST-04](CROSS-CUTTING.md#tst-04); counted once, here. The second run: [confirmed](VERIFICATION.md#v-inf-03).

<a id="inf-04"></a>
#### INF-04: `diebold_mariano` and `clark_west` default to `lags=0` and have no horizon keyword, so on an overlapping multi-step target the default rejects a true null on 25% to 60% of streams with no warning

- **Kind:** accumulated decision
- **Severity:** Medium. A documented default, but the neighbouring test takes `horizon` and
  sets its lags from it, and a forward target summed over `h` rows is the ordinary case.
- **Where:** `python/rheon/polars/_eval_compare.py` (`diebold_mariano`, `clark_west`,
  `lags: int = 0`).
- **What happens:** with `h`-step overlapping errors the loss differential is MA(`h - 1`);
  at `lags=0` its variance is understated by the factor the overlap adds.
- **Evidence:** `eval_size.py`, 1,000 null streams per cell, rejections at a nominal 5%:

  | n | h | `lags=0` (default) | `lags=h-1` | docstring's rule, fixed-b | same lags, `reference="normal"` |
  |---|---|---|---|---|---|
  | 250 | 1 | 0.063 | 0.063 | 0.058 | 0.094 |
  | 250 | 5 | 0.307 | 0.093 | 0.066 | 0.094 |
  | 250 | 20 | 0.592 | 0.083 | 0.052 | 0.116 |
  | 1000 | 5 | 0.291 | 0.103 | 0.069 | 0.085 |
  | 1000 | 20 | 0.595 | 0.090 | 0.067 | 0.079 |

  The docstring's rule with the fixed-b default holds the level to within 2 points; so the
  repair of 2026-12-13 works where the user sets `lags`. `clark_west` rejected 0.017 to 0.042
  at every setting on this design, whose adjusted differential is close to serially
  uncorrelated, so its `lags=0` default was not stressed here.
- **A better answer:** give both tests the `horizon` keyword `giacomini_white` has, with the
  docstring's own rule as the default lags, and warn when `lags=0` and the differential's
  first autocorrelation is several standard errors from 0.
- **Checked:** run (newest build).
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-inf-04).

<a id="inf-05"></a>
#### INF-05: without decay, `ramsey_reset` and `calibration_wald` reject a correct model about twice as often as their stated references; under decay `calibration_wald` never rejects

- **Kind:** implementation
- **Severity:** Low. Size off by a factor of two on two statistics under `half_life=inf`;
  the conservative case under decay is documented.
- **Where:** `emit_specification` (`ramsey_reset_<t>`, reference `chi2(2)` per
  `docs/DIAGNOSTICS.md:551`), `emit_calibration` (`calibration_wald_<t>`).
- **Evidence:** `spec_size.py`, 300 streams of 3,000 rows, correct linear model, Gaussian
  noise, share past the 5% value at the last row (and over rows 2,000 on):

  | statistic | `half_life=inf` | `half_life=200` |
  |---|---|---|
  | `ramsey_reset` | 0.117 (0.121), median 1.76 against 1.39 | 0.050 (0.045) |
  | `calibration_wald` | 0.080 (0.091) | 0.000 (0.000), median 0.45 against 1.39 |
  | `white` | 0.057 (0.064) | 0.050 (0.048) |

  The binomial standard error of 0.05 over 300 streams is 0.013, so 0.117 is 5 standard
  errors high. The mechanism was not traced (a guess: the out-of-sample residuals of the
  first rows, which carry the young fit's error and are correlated with powers of `pred`,
  never leave an undecayed sum).
- **A better answer:** trace it; if it is the first rows, fold a row at `resid /
  error_inflation` as the CUSUM statistics already do.
- **Checked:** run (newest build).

### Earlier findings rechecked (INF)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| LIN-02 | fixed for the robust forms | run, `ridge_se.py` | `se_coef_hc0` beside a ridge of 0.3 and 3 is 0.97 and 1.01 times the coefficient's spread on `ewridge`, 0.97 and 0.96 on `huber`. The classical `se_coef` still omits the ridge sandwich, as its documentation says: 1.11 and 1.93 times the spread. |
| LRV-01 | fixed | run, `ridge_se.py`, two builds | `quantile(0.5)` with ridge 0.3 and 3: 0.43 and 0.18 of the spread in the build of 2026-12-13, 1.08 and 0.96 in the newest. |
| PY-01 | fixed, and replaced by [INF-01](#inf-01) | run, `eval_size.py`, `gw_power.py` | The over-rejection is gone; the default now cannot reject on short samples. |
| PY-02 | fixed in part | run, `eval_size.py` | `diebold_mariano` and `clark_west` take fixed-b at positive lags and hold 5.2% to 6.9% at the docstring's lags; `giacomini_white` still reads chi-square. |
| LRV-04 | fixed | run, `quick.py` | `hac_kernel` beside `robust_se_lags` alone is refused with a message that names what reads it. |
| LRV-02, LRV-03 | not rechecked | | |
| SEQ-01, SEQ-02, SEQ-03 | not rechecked | | |
| STC-01 | not rechecked | | |
| PY-03 to PY-10, LIN-01, LIN-03 to LIN-07 | not rechecked | | |

### Checked and found sound (INF)

- `ewridge`'s classical `se_coef` at the defaults: 0.94 to 1.09 times the sampling spread and
  0.94 to 0.97 coverage at a nominal 0.95 from row 30 to row 1,199, with no decay and at a
  half-life of 100, on iid Gaussian and on t(3) noise with a t(4) feature (`se_cov.py a`, `b`).
- The same under unequal weights (lognormal, log-sd 1): 0.99 to 1.12 times the spread, 0.92
  to 0.97 coverage from row 30 on, so a reading of 0.4 to 0.8 of the spread in
  warm-up was not reproduced on this weight pattern (`se_cov.py a`).
- `se_coef_hc0` on heteroskedastic noise: 1.03 to 1.15 times the spread without decay from
  row 30, 1.01 to 1.04 under a half-life of 100 once served (`se_cov.py b`).
- `se_coef_hac` at `robust_se_lags=20` on AR(0.8) features and noise, from row 120 on: 0.92 to 0.97 of the
  slope's spread and 0.85 to 0.91 of the intercept's, which is Bartlett's own truncation bias
  at 20 lags (computed: 0.95 and 0.89), not a defect (`se_cov.py c`).
- `rls`'s `se_coef`: 1.19 to 1.20 times the spread at row 30, 1.05 to 1.11 at row 60, 1.03 to
  1.07 at rows 120 to 300, with coverage 0.95 to 0.98: wide early and never narrow (`se_cov.py d`).
- `ljung_box`, `breusch_pagan`, `arch_lm`, `white`, `break_wald`, `jarque_bera`,
  `studentized`, `cusum` and `cusum_sq` on a correct model at a half-life of 200, Gaussian
  noise, iid or AR(0.9) feature: 4.2% to 5.4% past the 5% value, 0.27% to 0.37% past 3 for the
  two CUSUMs (`spec_size.py`). On t(5) noise `jarque_bera` rejects on every row, as it should.
- The conformal band on Gaussian noise at 0.5, 0.9 and 0.99 from row 100 on: within 3
  binomial standard errors of the level, widths within 1% of the oracle's. On t(3) noise the
  0.5 and 0.9 bands are at level from row 500 on (the 0.9 band reads 0.909 on rows 100-500)
  (`conf_cov.py a`).

### Leads not confirmed (INF)

- On GARCH(1,1) noise the 0.9 band covers 0.94 in the calmest fifth of rows and 0.83 in the
  most volatile fifth (0.94 and 0.85 at a half-life of 200): the band is marginal, scaled by a
  slow residual scale. Whether a faster scale (`sigma` at its own half-life) would narrow the
  gap was not run (`conf_cov.py b`).
- `se_coef_hc0` beside `quantile(0.5)` read 12% wide at ridge none (1.12 times the spread,
  `ridge_se.py`), in line with an earlier reading of 16%; the cause (the density's bandwidth) was not
  traced.
- A report that `ewridge`'s `se_coef` under unequal weights reads 22% low at the first served
  rows: not reproduced with lognormal weights; a few very heavy rows early in a stream were
  not tried.
- `conformal` at 0.99 covers 0.978 in the first 500 rows on GARCH noise: reproduced in kind
  (0.981 on rows 0-100, 0.986 on rows 100-500) and explained by [INF-03](#inf-03).
- `emit_breaks` and `emit_white` are said to cost about `k^2.4` a row: not timed.
- `giacomini_white` under `half_life`: the same uncentred form is used; the ceiling there
  would be the Kish size over `lags + 1`. Not run.
- Why `ramsey_reset` over-rejects without decay ([INF-05](#inf-05)): not traced.

<a id="area-skt"></a>
## Sketches, window operators, isotonic and clustering (SKT)

### Coverage (SKT)

Read: the builders' docstrings for `tdigest`, `ddsketch`, `isotonic`, `kmeans`, `gmm` and the
window operators (`python/rheon/polars/ops.py`, `_spec_tdigest.py`, `_spec_ddsketch.py`,
`_spec_isotonic.py`, `_spec_cluster.py`); the start of `gmm`
(`crates/rheon-core/src/cluster/gmm.rs:40-92, 1026-1113`); the quantile anchor in
`crates/rheon-polars/src/windows.rs:931-956`, `formula.rs:313, 1448-1470` and
`windows/profile.rs:546-1190`; the operator table of `docs/WINDOWS.md`; the changelog entries
and the `git log` of the area's files. The rest of the Rust in the area (about 38,000 lines) was
not read line by line.

Ran, under the newest build unless said: sketch quantiles against exact quantiles on eight
streams (`sk1.py`; `tick.py` also under 2.2.0), decayed and windowed sketches with unequal weights on a Poisson clock
(`sk2.py`), the decayed `tdigest` across a level shift (`td2.py`) and on gapped data
(`td3.py`), `ewm_quantile` on drifting levels (`wq1.py`, also the 2.2.0 build), the anchor by
entry point (`ctr2.py`), `ewm_profile(stat="quantile")` (`prof1.py`, also the builds of
2026-12-11, 2026-12-13 and 2.2.0), rolling operators against Polars 2.1.0 and brute force
(`roll1.py`, `roll2.py`), `isotonic` against scikit-learn (`iso1.py`), `kmeans` (`km1.py`,
`km2.py`) and `gmm` (`gm1.py`, `gm2.py`, also the build of 2026-12-11 and 2.2.0).

Not covered: `psquared.rs`, `held_median.rs`, `window_moments.rs`, the cross-sectional
operators (`windows/cross*.rs`, about 2,600 lines new since 2026-12-13), `windows_frame/closes.rs`,
`rolling_max(since=)`, `stl`/`mstl`, `micro`, forward (`reverse=True`) windows, temporal clocks
and sessions, saved window states, and cost scaling beyond the per-row figures quoted below.

### How this area got here (SKT)

The quantile surfaces arrived in three steps and share one bucket scheme. `ewm_quantile` came
first (2026-10-24) as a log-bucket sketch with relative accuracy `tanh(1/128)`; `ewm_profile`
(2026-11-23, plan entry 560) reused that sketch for its per-bin quantile; the `ddsketch` model
(2026-11-23, plan entry 544) took the same buckets and added hard windows, and `tdigest`
(2026-11-22) was added beside it as the rank-accurate sketch without windows. All three
log-bucket surfaces were therefore accurate relative to zero. An earlier finding (WIN-01,
2026-12-11) showed what that does to a level: the repair added `center=` to `ewm_quantile`
alone (commit `f91ab38`, 2026-12-13, default `0.0`), and a second change the same day (commit
`18c18b4`) made the Python default `"first"` (changelog, "`rp.ops.ewm_quantile` default
`center="first"`", released in 2.2.0). The Rust default stayed `Fixed(0.0)` so that default states keep their
bytes, `ewm_profile` kept calling the sketch with the Rust default, and `ddsketch` got no
anchor. The sum today: one operator, through one entry point, is right on a stationary level;
the same operator written without the key, the per-bin profile quantile and the only
hard-window quantile model still quantise a level in steps of 1.6% of its distance from zero
([SKT-02](#skt-02), [SKT-04](#skt-04), [SKT-05](#skt-05)), and the repaired default degrades as a series moves away from its
first value ([SKT-03](#skt-03)). `tdigest` gained a decay on 2026-12-16 (plan entries 766 and 777); it
holds its documented accuracy on smooth data and exceeds it several times on gapped data
([SKT-06](#skt-06)).

`gmm` (2026-11-24, plan entry 506) starts by fitting a buffer at each doubling. Its start
conditions were tightened three times: an out-of-sample separation test (commit `434e38b`,
2026-11-29), a rule that only identified fits are carried (2026-12-01, plan entry 584), and a
level spent over the tries so that a retried start cannot pass by repetition (commit
`6900455`, 2026-12-02). Each is sound for rows that arrive in exchangeable order. Each scores
the previous try's fit on "the rows added since", which for a stream is the newest half; on
regimes that persist, the two halves differ in their mix and the start never opens ([SKT-01](#skt-01)).
`kmeans` took the opposite route, a fixed count of 500 warm-up rows, which is unit-free and
harmless on long streams and withholds every row of a short group ([SKT-07](#skt-07)).

The rolling operators and `isotonic` were built against a third-party oracle from the start
(Polars' `rolling_*_by`, scikit-learn's `IsotonicRegression`) and hold to it bit for bit or to
one unit of rounding on irregular clocks, ties, gaps, weights and every `closed`. That history
is benign.

### Findings (SKT)

<a id="skt-01"></a>
#### SKT-01: `gmm` at the defaults never starts on regimes that persist, and withholds the whole stream as `not_converged`

- **Kind:** theory, accumulated decision
- **Severity:** High. Every output null for 60,000 rows of three well-separated clusters once a regime lasts about 100 rows; `kmeans` labels 99% of the same rows at 94 to 96%.
- **Where:** `crates/rheon-core/src/cluster/gmm.rs:1026-1113` (`try_start`), the design comment at `:46-84`; `rp.spec.gmm` with every start setting at its default (`delta_bic=10`, `tol=1e-3`, `max_iter=100`, `max_state_bytes=262144`).
- **What happens:** The start fits the buffer at each doubling and opens only when the previous try's fit, scored on the rows added since, (a) separates `K` from `K - 1` components and (b) is beaten by the new fit by at most `3 p / n` nats a row. Both tests read "the rows added since the last try" as a held-out sample of the same distribution. On a stream they are the newest half. When cluster membership persists from row to row, the newest half holds a different share of each cluster than the older half, so the new fit gains more than `3 p / n` on them (for `K = 3` in two dimensions `p = 17`; at `n = 8,192` the allowance is 0.006 nats, and a mixing-weight change from (1/3, 1/3, 1/3) to (0.4, 0.3, 0.3) alone costs about 0.01). The model then reports `not_converged`, although EM converged; once the buffer is full (roughly 10,000 rows of two features at the default cap) the same test repeats on each renewed buffer and fails the same way. Nothing ever forces a start (`gmm.rs:83-84`), and the default `min_weight` of 0 gives no other route.
- **Evidence:** `gm2.py`: three bivariate normal clusters at (0,0), (4,0), (2,3.5), unit covariance, second feature multiplied by 1e4; the cluster changes with probability 1/dwell a row; 60,000 rows, `half_life=inf` (the builder requires a `half_life`) and 5,000 rows, two seeds; `kmeans(n_clusters=3)` on the same frame beside it.

  | mean dwell (rows) | `gmm` share of rows labelled (seed 1, seed 2) | first labelled row | `kmeans` share labelled, accuracy |
  |---|---|---|---|
  | 1 (independent rows) | 0.996, 0.998 | 256, 128 | 0.992, 0.959 |
  | 5 | 0.991, 0.991 | 512, 512 | 0.992, 0.959 |
  | 20 | 0.932, 0.996 | 4,096, 256 | 0.992, 0.959 |
  | 100 | 0.000, 0.273 | never, 43,592 | 0.992, 0.94 to 0.96 |
  | 400 | 0.000, 0.000 (0.000, 0.092 at half-life 5,000) | never (54,490) | 0.992, 0.944 |

  Where `gmm` does start, its labels are as accurate as `kmeans`' (0.945 to 0.964), so the withheld rows would have been served correctly. At a dwell of 100 or 400 rows the reason reported on 41,500 to 59,000 of the 60,000 rows is `not_converged`. `gm1.py` gives the same on three blocks of 4,000 rows (0 of 12,000 labelled).
- **How it got here:** the batch start of 2026-11-24 (plan entry 506) had BIC alone; the out-of-sample separation test was added on 2026-11-29 (commit `434e38b`) to stop a component pinned to a few rows; the "stopped moving" test and the spending of the level over the tries followed on 2026-12-01 and 2026-12-02 (plan entry 584, commit `6900455`). Each closed a way to start too early on independent rows. None was run against rows in time order with persistence; the docstring's pointer to `hmm` "when regimes persist across rows" is the only trace of the case, and it reads as advice about model choice, not as a warning that `gmm` will emit nothing.
- **Since:** the build of 2026-12-11 shows the same shares at dwell 100 and 400 (`gm2.b1.out`); identical in 2.2.0.
- **A better answer:** make the held-out sample exchangeable with the fitted one: split the buffer by interleaving (every second row, or a seeded random half) rather than by age, so both halves see the same mix whatever the arrival order; the Ville spending over tries carries over unchanged. Failing that, test convergence on the component means and covariances rather than on the log-density of the newest rows, which is dominated by the mixing weights. Report a reason of its own when the two halves differ, and say in the docstring that the start assumes rows in exchangeable order.
- **Checked:** run (newest, 2.2.0, 2026-12-11); mechanism read.
- **The lead's note:** Also filed as [DEC-01](CROSS-CUTTING.md#dec-01) and [OUT-05](CROSS-CUTTING.md#out-05); counted once, here. The second run: [confirmed](VERIFICATION.md#v-skt-01). The lead's own run ([the lead's checks](VERIFICATION.md#the-leads-checks)), `lead_withheld.py`: three well-separated clusters with a mean dwell of 50 or 400 rows are null on all 30,000 rows (`not_converged` on 29,488 and 25,904 of them), and served from row 128 when the mean dwell is one row; `kmeans` withholds 500 rows in each case; identical under the newest build and the 2.2.0 build. In the released 2.2.0.

<a id="skt-02"></a>
#### SKT-02: `ewm_profile(stat="quantile")` buckets relative to zero, so the seasonal pattern of a level collapses to two values

- **Kind:** implementation, accumulated decision
- **Severity:** High. No setting avoids it; on a level of 100 with a daily pattern of amplitude 0.2 the profile is off by 7 noise standard deviations at the median and takes 2 distinct values across the day.
- **Where:** `crates/rheon-polars/src/windows/profile.rs:546, 574, 589, 616, 818, 1182, 1190` (every push and read passes `QuantileCenter::default()`, which is `Fixed(0.0)`, `windows.rs:943-947`); `rp.ops.ewm_profile(stat="quantile")` has no `center`.
- **What happens:** the per-bin quantile uses the log-bucket sketch of `ewm_quantile` with its buckets anchored at zero, so its step is 1.57% of the value: 1.57 at a level of 100. A pattern smaller than the step cannot be represented.
- **Evidence:** `prof1.py`: 60 days of 96 rows, `x = base + 0.2 sin(2 pi phase) + 0.05 e`, `bins=24`, half-life 20 days, `closed="left"`, the last day against the exact decayed median of each bin's earlier rows.

  | series | error / noise sd, median | max | distinct outputs in the last day | `stat="mean"` max error / sd |
  |---|---|---|---|---|
  | `base = 100` | 7.17 | 9.66 | 2 | 1.7e-12 |
  | `base = 0` (same draws) | 0.007 | 0.019 | 43 | 2.8e-15 |

  The pattern's full range is 8 noise standard deviations, so the error is the size of the signal.
- **How it got here:** the profile reused the window sketch (plan entry 560, 2026-11-23). The repair of WIN-01 (2026-12-13) gave `ewm_quantile` an anchor and left the Rust default at zero to keep saved bytes; the profile's calls were updated only to pass that default.
- **Since:** the build of 2026-12-11 (identical output in all four builds run).
- **A better answer:** anchor each bin's sketch at the bin's first value, as `ewm_quantile` does per stretch, or better at the bin's running decayed mean, which the profile already holds for `stat="mean"` and which keeps `|x - c|` at the scale of the spread; expose `center=` for the ratio-scale case.
- **Checked:** run (builds of 2026-12-11, 2026-12-13, 2.2.0, newest); code read.
- **The lead's note:** Also filed as [API-03](CROSS-CUTTING.md#api-03); counted once, here. The second run: [confirmed](VERIFICATION.md#v-skt-02). The profile of a series near zero (returns, residuals, spreads) is sound; the title would be more exact as "of a level far from zero". In the released 2.2.0.

<a id="skt-03"></a>
#### SKT-03: the default anchor of `ewm_quantile` is the stretch's first value, so the error grows with the distance travelled since

- **Kind:** theory, accumulated decision
- **Severity:** Medium. Sound on a stationary level; on a random-walk price the median is off by 0.03 to 0.08 window standard deviations at the median and up to 0.8 at worst, and on a trending level by 0.6 to 5; the bound is documented but nothing reports when it binds.
- **Where:** `python/rheon/polars/ops.py:683` (`center="first"`), `crates/rheon-polars/src/window_quantile.rs:445`.
- **What happens:** values are bucketed as `x - c` with `c` fixed at the first finite value of the stretch, and the bucket width is 1.57% of `|x - c|`. A decayed window's spread stays the size of the recent moves while `|x - c|` grows with everything since the stretch began, so the step overtakes the spread once the series has moved about 60 window standard deviations from its start. The anchor resets only at a gap past `gap_cap`, a session change or a clock reset; a stream with none of these (a continuous market, a sensor) never re-anchors.
- **Evidence:** `wq1.py`: 400,000 rows on a unit clock, 60 probe rows, against the exact decayed quantile (numpy `inverted_cdf` convention). Error in units of the window's decayed standard deviation, (median, max) over the probes; the sampling error of a decayed median is about `1.25 / sqrt(2.885 h)` of that unit (0.165 at `h = 20`, 0.052 at 200, 0.016 at 2,000).

  | stream | half-life | distance from first value / window sd | median (0.5) | 0.95 level | `center=0.0` median |
  |---|---|---|---|---|---|
  | random walk from 100, step 0.01 | 20 | 37 | 0.081, 0.565 | 0.116, 0.788 | 7.2, 25 |
  | | 200 | 12 | 0.028, 0.153 | 0.029, 0.138 | 2.0, 6.1 |
  | | 2,000 | 4 | 0.008, 0.055 | 0.010, 0.066 | 0.78, 1.7 |
  | AR(1) level 4.25, sd 0.05 | 20 to 2,000 | 0.6 to 1.8 | at most 0.002, 0.029 | at most 0.005, 0.030 | 0.29 to 0.84 |
  | `100 + 1e-4 t + 0.05 e` | 20 | 425 | 0.78, 5.0 | 0.80, 5.3 | 6.0, 22 |
  | | 200 | 357 | 0.64, 3.8 | 0.76, 4.1 | 5.4, 18 |
  | | 2,000 | 75 | 0.16, 0.80 | 0.17, 0.85 | 0.99, 3.3 |

  On the random walk at half-life 200 the median error is 0.5 of the statistic's sampling error and the worst 3; on the trend it is 12 and 70.
- **How it got here:** `center=` was added with default `0.0` (2026-12-13) and the default moved to `"first"` after a measurement that `"first"` was never worse than `0.0` by more than 0.015 spreads on the streams tried; those streams were stationary about their start. The docstring names the case ("drifts far from its start") and offers a constant.
- **Since:** 2.2.0 (the default before was `0.0`, which is worse on every row of the table).
- **A better answer:** let the anchor follow the series. A decayed sketch can re-anchor at the current decayed median whenever `|median - c|` exceeds a multiple of the window's spread, by re-bucketing its few hundred occupied buckets (an `O(buckets)` step taken rarely); or, for the half-life form without a hard window, read from the decayed t-digest the repository now has, which is exact under translation. Until then, document the rule of thumb (error of about 0.016 times the distance from the first value) beside the default.
- **Checked:** run (newest and 2.2.0, identical).

<a id="skt-04"></a>
#### SKT-04: the `ddsketch` model has no anchor, is the only hard-window quantile model, and its docstring recommends it for prices

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. The output keeps its stated relative accuracy, but on a yield or price level that means steps of 1.57% of the level: 1.4 to 1.65 window standard deviations off on a yield near 4.25, and on a price near 100 in ticks of 1/64 every level from 0.01 to 0.99 reads the same value, below the sample's 1% quantile.
- **Where:** `crates/rheon-core/src/ddsketch.rs` (no anchor in the store); `python/rheon/_spec_ddsketch.py:34-38` ("positive-scale quantities (latencies, sizes, prices, or losses)"); `_spec_tdigest.py` ("Use `ddsketch` for hard-window quantiles").
- **What happens:** relative accuracy is the right contract for a ratio-scale quantity. A price or yield is positive but is an interval-scale level: what matters is its spread, which is a small fraction of the level. The docstring's own list sends such a series to this model, and `tdigest` refuses `window_rows` and `window_size`, so a hard-window quantile of a level has no accurate model form.
- **Evidence:** `sk2.py` (60,000 rows on a Poisson clock, exponential weights with 5% zeros, `y = 4.25 + 0.3 sin(t / 9000) + 0.02 e`), against the exact weighted quantile of the same rows, levels 0.05, 0.5, 0.95:

  | spec | max rank error | max error / window sd |
  |---|---|---|
  | `tdigest(half_life=1000)` | 0.011 | 0.046 |
  | `ddsketch(half_life=1000)` | 0.425 | 1.38 |
  | `ddsketch(window_size=2000)` | 0.444 | 1.65 |
  | `ddsketch(window_rows=2000)` | 0.442 | 1.65 |

  The same three `ddsketch` specs on lognormal and on zero-centred heavy-tailed returns are within 0.020 window sd and 0.015 rank. `tick.py`, at the defaults on 50,000 rows of `round((100 + 0.1 e) * 64) / 64`, undecayed and with `window_rows=2000`: all seven levels from 0.01 to 0.99 read 99.6368, where the exact quantiles run from 99.766 to 100.234 (identical in 2.2.0). `sk1.py`: on `-250 + 0.5 e`, `q0.99` reads -250.487 against -248.835.
- **How it got here:** the model and `ewm_quantile` shared the bucket scheme from the start; the anchor added on 2026-12-13 went to the operator only.
- **Since:** 2.2.0 gives the same figures (`sk2.py`, `tick.py`); older builds were not run (the decayed `tdigest` in `sk2.py` does not exist before 2026-12-16).
- **A better answer:** give `ddsketch` the same `center=` (a constant, `"first"`, or a moving anchor as in [SKT-03](#skt-03)), or allow a hard window on a rank-accurate sketch; and take "prices" out of the docstring's list until then, pointing a level to `rp.ops.rolling_quantile` (exact) or `tdigest`.
- **Checked:** run (newest and 2.2.0); docstrings read.
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-skt-04). A tighter `relative_accuracy` (1e-4) removes the effect on a level, at a cost in state; that belongs beside the entry's better answer.

<a id="skt-05"></a>
#### SKT-05: `ewm_quantile` without a `center` key means `"first"` from the Python builder and `0.0` everywhere else

- **Kind:** accumulated decision, implementation
- **Severity:** Medium. The same operator and settings give a median right to 0.001 standard deviations or wrong by 10, depending on which layer wrote the expression.
- **Where:** `python/rheon/polars/ops.py:683, 357-358` (the builder always writes `"center": "first"`); `crates/rheon-polars/src/windows.rs:943-947` and `:991` (`QuantileCenter::default()` is `Fixed(0.0)`, the serde default); `crates/rheon-polars/src/formula.rs:313` (a formula's operator starts from that default and changes it only when the key is present, `:1448`).
- **What happens:** when the Python default moved to `"first"`, the default of the operator's stored and parsed form stayed `0.0` so that existing states keep their bytes. A formula written by hand, in a spec file or through the Rust crate, without the key, therefore runs the pre-repair behaviour with no warning, while the documentation of the default says `"first"`.
- **Evidence:** `ctr2.py`: `x = 100 + 0.05 e`, 5,000 rows, half-life 50, against the exact decayed median. The builder's expression is `@po:["ewm_quantile",["col","x"],{"center":"first",...}]`; the same expression without the key was built through the package's own operator constructor.

  | form | error / sd, median | max | distinct outputs in 4,000 rows |
  |---|---|---|---|
  | Python builder (writes `"first"`) | 0.000 | 0.001 | 265 |
  | no `center` key | 9.89 | 10.03 | 2 |

  Not run through the command line or the Rust crate, which cannot be built here; the default they take is read from `formula.rs:313`.
- **How it got here:** commit `f91ab38` (2026-12-13) added the option with default `0.0` in both layers; the later default change touched the Python signature and the documentation only, with the note that "saved window states preserve their stored center".
- **Since:** 2.2.0.
- **A better answer:** one default. Keep old states on `0.0` by the state's schema version (the loader already knows it), and make the parsed form's default `"first"` too; or refuse a quantile operator written without `center` outside a loaded state.
- **Checked:** run (newest) for the two forms; the non-Python entry points read only.

<a id="skt-06"></a>
#### SKT-06: `tdigest`'s documented rank error holds on smooth data only; on gapped data it is seven times larger and the read is a value that never occurred

- **Kind:** theory
- **Severity:** Medium. The docstring gives a maximum rank error of 2.0e-3 ("bounded under 3.8e-3") at the default compression and 7.1e-3 under a decay; near a gap the error is 0.026, and after a level shift under a decay it is 5.9 times the quantile's own rank standard error.
- **Where:** `python/rheon/_spec_tdigest.py` (Notes, "Accuracy and tail means", "Accuracy under a decay"); `crates/rheon-core/src/tdigest.rs` (merge and read).
- **What happens:** a t-digest merges neighbouring centroids by rank alone, so one centroid can hold rows from both sides of a gap, and the read interpolates between centroid means. The rank error is then bounded by a centroid's share, about `(2 pi / compression) sqrt(q (1 - q))` (0.027 at `q = 0.25`, compression 100), not by the figures measured on unimodal continuous draws. A level shift under a decay, a bimodal series and discrete data all have such gaps.
- **Evidence:** `td3.py`: 100,000 rows in random order, 22.5% at `4.25 + 0.02 e` and the rest at `104 + 0.02 e`, no decay, 10 seeds, read at the last row.

  | level | exact | reads at compression 100 (min to max) | worst rank error | at compression 200 |
  |---|---|---|---|---|
  | 0.22 | 4.287 | 4.288 to 36.03 | 0.0055 | 4.288 to 8.73, 0.0042 |
  | 0.23 | 103.95 | 45.72 to 74.77 | 0.0064 | 57.29 to 102.33, 0.0064 |
  | 0.24 | 103.96 | 99.81 to 103.66 | 0.0164 | 100.71 to 103.96, 0.0164 |
  | 0.25 | 103.96 | 102.74 to 103.86 | 0.0264 | 103.962 to 103.963, 0.0015 |
  | 0.50 | 103.99 | 103.9925 to 103.9927 | 0.0009 | 0.0005 |

  The sampling standard error of the rank at these levels is 0.0013. `td2.py`: the same two levels in time order with a shift at row 30,000, exponential weights, `half_life=5000`: at row 40,768 `q0.25` reads 101.41 against an exact 103.94, a rank error of 5.85 standard errors at the window's Kish size of about 7,100. At half-lives of 20 and 200 the worst over the probes is 0.30 and 0.48. On Poisson(3) counts (`sk1.py`) `q0.99` reads 7.71 where every row is an integer and the exact quantile is 8.
- **A better answer:** state the bound that holds for any data, the centroid's share, in the docstring beside the measured figures, and say that a read between two modes is an interpolation. To remove the artefact, keep each centroid's smallest and largest value (16 more bytes a centroid) and read a rank that falls inside a centroid from its own range, and one that falls between two centroids as the nearer edge, so no read lies in a gap.
- **Checked:** run (newest).
- **The lead's note:** The second run: [confirmed](VERIFICATION.md#v-skt-06). The rank error understates what a user sees: at a level of 0.23 the value read is 55 to 76 where the exact quantile is 103.95 and no row lies between 4.4 and 103.9. Counted Low (filed Medium): the second run: the documented figures are benchmarks on four continuous distributions and the effect is a known property of the method; what needs repair is wording that reads as a guarantee.

<a id="skt-07"></a>
#### SKT-07: `kmeans` withholds its first 500 rows whatever the problem, so a group of 500 rows or fewer never gets a label

- **Kind:** accumulated decision
- **Severity:** Medium. A realistic edge (short groups) has its whole output withheld, and on long streams the 470 rows withheld beyond a 30-row warm-up would have been labelled at 95.7% against 96.0% later.
- **Where:** `python/rheon/_spec_cluster.py` (`warm_rows`, default `max(500, n_clusters)`); `crates/rheon-core/src/cluster/kmeans.rs`.
- **What happens:** the seeding buffer is a fixed count of rows, independent of the number of clusters, of the features and of how separated the rows are; a group shorter than it is reported `below_warm_rows` throughout.
- **Evidence:** `km1.py`, groups of 100, 300, 499, 500, 501, 800 and 2,000 rows of three clusters, `n_clusters=3`: labelled rows 0, 0, 0, 0, 1, 300, 1,500. `km2.py`, 20 seeds of 3,000 independent rows (second feature multiplied by 1e4):

  | `warm_rows` | accuracy, rows 500 to 3,000 (mean, min) | accuracy of the rows the default withholds | rows labelled among the first 500 |
  |---|---|---|---|
  | 30 | 0.9602, 0.9540 | 0.9570 (min 0.9398) | 470 |
  | 100 | 0.9603, 0.9532 | 0.9577 (min 0.9418) | 400 |
  | 500 (default) | 0.9601, 0.9532 | withheld | 0 |
- **A better answer:** a warm-up that scales with the problem, such as `max(10 * n_clusters, 4 * n_clusters * len(features))` rows, or a start test in the spirit of the other models (seed once every cluster of the trial fit holds a minimum Kish weight); keep 500 as an upper limit, not as the floor.
- **Since:** not checked in older builds.
- **Checked:** run (newest).
- **The lead's note:** Also filed as [DEC-06](CROSS-CUTTING.md#dec-06); counted once, here.

<a id="skt-08"></a>
#### SKT-08: weights below about 1e-154 or above 1e154 leave `tdigest` and `ddsketch` null on every row with no reason

- **Kind:** implementation
- **Severity:** Low. The scale is far from any realistic weight; the defect is that the outputs are null with `withheld_reason` null too.
- **Where:** the Kish recursion `S <- S + w**2` shared by both models (`_spec_tdigest.py`, "Update equation").
- **What happens:** `w**2` underflows to 0 or overflows to infinity, Kish's size is `0/0` or `inf/inf`, and the level test fails on a NaN without setting a reason.
- **Evidence:** `td3.py`, 5,000 standard normal rows, constant weight: at 1 and 1e-100 one null (`level_beyond_sample`); at 1e-160 and 1e160, 5,000 nulls in both models and `withheld_reason` null on all of them.
- **A better answer:** form Kish's size from weights divided by a running scale (the first positive weight), or report a reason when it is not finite.
- **Checked:** run (newest).

### Earlier findings rechecked (SKT)

| ID | Status at bf97942 | How checked | Note |
|---|---|---|---|
| WIN-01 | fixed in part | run (`wq1.py`, `prof1.py`, `sk2.py`, `ctr2.py`) | `ewm_quantile` from the Python builder is now right on a stationary level (error at most 0.03 window sd). The same defect stands in `ewm_profile(stat="quantile")` ([SKT-02](#skt-02)), in the `ddsketch` model ([SKT-04](#skt-04)), in the operator written without `center` ([SKT-05](#skt-05)), and returns with drift ([SKT-03](#skt-03)). |
| TKT-03 | fixed | run (signature under the 2026-12-13, 2.2.0 and newest builds; `wq1.py`) | The default is `"first"` since 2.2.0; on the stationary level it is 0.002 against 0.29 to 0.84 window sd for `0.0`. Its limit is [SKT-03](#skt-03). |
| WIN-03 | not rechecked beyond the text | read; `roll2.py` | The docstring and the guide state which quantity the backward mean is; the operator equals Polars' `ewm_mean_by` to 6e-14 on distinct and tied stamps. No option for a held value was added. |
| WIN-02 | not rechecked | | The z-score recipe was not run. |
| TKT-01, TKT-02 | not rechecked | | Outside the files of this area (`gram.solve`, the bandwidth rule). |

### Checked and found sound (SKT)

- `rolling_max`, `rolling_min`, `rolling_quantile` (`nearest` and `linear`) and `rolling_rank` equal Polars' `rolling_*_by` bit for bit on a regular clock and on an integer clock with ties and long gaps, for `closed` of `right`, `left`, `both` and `none` (rank: `right`, `both`), null pattern included; and equal a brute-force reference on a Poisson clock (`roll1.py`, `roll2.py`).
- `ewm_sum(half_life=inf, window_size=)` equals `rolling_sum_by` to 5e-13 for each `closed`; the decayed windowed sum equals brute force to 7e-16 relative for each `closed`; `ewm_mean` equals `ewm_mean_by` to 6e-14 with ties (`roll2.py`).
- `isotonic` equals scikit-learn's `IsotonicRegression` fitted on the earlier rows to 3e-16, with matching nulls, in six settings: rounded and continuous features far from zero, weights with zeros, `increasing=False` with `y_min`/`y_max`, `out_of_bounds` of `nan` and `clip`, `window_rows` (`iso1.py`); 1 to 4 microseconds a row.
- `kmeans` at the defaults is invariant to feature units bit for bit (labels identical under scalings of (1, 1e4) and (1e-3, 1e-3)), and its accuracy over the second half of 20,000 rows equals batch scikit-learn on standardised features (0.959 to 0.967 against 0.959 to 0.964) for independent, persistent and block arrival, with and without a half-life (`km1.py`); about 1 microsecond a row.
- Undecayed at the defaults, worst rank error over five probe rows and seven levels, in rank standard errors: `tdigest` 1.9 on heavy-tailed returns, 1.2 on lognormal and at most 1.2 on levels far from zero (4.25, 100, -250); `ddsketch` 0.8 on returns, 1.2 on lognormal and 1.0 on zero-inflated data (`sk1.py`). On zero-inflated data `tdigest` reads 1.7e-7 where the exact quantile is 0, a value error of no size.
- Decayed `tdigest` and decayed or windowed `ddsketch` with unequal weights on a Poisson clock, on lognormal and return data: rank error at most 0.0043 and 0.015, expected shortfall within 1.9% and 0.2% of the exact weighted tail mean; windowed `weight_sum` exact to 1e-14 (`sk2.py`). Decayed `tdigest` at half-lives of 20 and 200 rows: at most 0.5 rank standard errors, 6 microseconds a row with five levels (`td2.py`).
- The level gate of both sketches opens as documented under unit weights: rows 1, 3, 19 and 99 withheld for levels 0.5, 0.25/0.75, 0.05/0.95 and 0.01/0.99 (`sk1.py`).
- `gmm` on independent rows starts at row 128 to 512 and labels as accurately as `kmeans` (`gm2.py`).

### Leads not confirmed (SKT)

- `tdigest` under a decay reads `weight_sum` before the row's own decay (0.28% above the decayed sum at the row's stamp in `sk2.py`); this matches its documentation and the other models, and was not pursued.
- Whether `ddsketch(window_size=, closed=)` and `isotonic(window_size=, closed=, half_life=)` treat a row at exactly the window's age as documented was not run; only `closed="right"` on a continuous clock was.
- `classification_metrics`' `pr_auc` reading high from its sketch was not run; it lies outside the files read here.
- `micro` (`eps` in standardised units, pruning cadence) and `kmeans`' `split_merge` after a regime disappears were not run.
- The cross-sectional operators with `carry=True` and the exact order paths added since 2026-12-13 were not run against a reference.
- Cost: no scaling run was made for `rolling_quantile`, `ewm_quantile` with a window, or `tdigest` with many levels; the per-row figures above are single runs, not minima of repeats.
