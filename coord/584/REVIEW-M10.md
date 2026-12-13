# REVIEW M10: `qp`, `lincon`, `constraint`, `shrink`, `sandwich`, `root`, `family`, `influence`

Code read at `rheon/main` 3d174eac1: every line of `qp.rs`, `qp_tests.rs`, `lincon.rs`, `shrink.rs`, `shrink/tests.rs`,
`root.rs`, `family.rs`, `influence.rs` and `constraint.rs`, and every changed line of `sandwich.rs`
(`git diff v2.0.0 3d174eac1`) with the code around it; `root/tests.rs` by its cases. The wiring: `ewridge/bounded.rs`,
`gramfit/qp.rs`, the constraint projections in `ewridge.rs` (`project_raw_constraints`, `project_scaled_constraints`,
`project_centred_constraints`) and `rls.rs` (`constraint_proj`, `solve`), `ewridge/unread.rs`, `EwRidgeCfg`'s trailing
field chain, `rheon-polars`' `spec/diagnostics.rs` (`check_robust_se`, the cap), `spec/readiness.rs`, `spec.rs`'s
readiness defaults, `checks.rs` (the sandwich's, Cook's distance's and DFBETAS's reads and folds), `bank/fields.rs` and
`stream.rs`'s emission; the Python text for `coef_min`/`coef_max`/`coef_sum`, `constraints`, `robust_se_types`,
`emit_cooks_distance`, `emit_dfbetas` (`_spec.py`, `spec.py`, `gram.py`); `tests/test_robust_se_types.py`,
`test_specification_influence_ext.py`, `test_linear_constraints.py` and `test_ewridge_bounds.py` by their cases and
oracles; `ewridge/bounded_tests.rs`; MODELS, DIAGNOSTICS and the CHANGELOG entries for the part. No build was run.
`ewcov.rs`'s and `ewclass.rs`'s use of `shrink` (M11), `glm.rs`'s use of `family` (M8) and `formula/scalar.rs`'s use of
`root` (P2) were not read line by line.

Numbers marked *replica* come from numpy ports of the Rust formulas, and the rest from scipy, statsmodels and
scikit-learn, all under `.claude/coord/584/M10-evidence/`:
`qp_port.py` (a line-for-line port of `solve_qp`), `qp_fuzz2.py`, `qp_exact.py`, `qp_case.py`, `qp_warm_chain.py`,
`proj_port.py`, `hc_sim.py`, `hc_sim2.py`, `hc_sim3.py` (`hc_sim3.out`), `hc_oracle_power.py`, `oas_check.py`,
`robust_constrained.py`.

## Verdict

The solvers are sound where their problem has one answer. The active-set QP replica agrees with an exhaustive
enumeration of active sets on 3,000 positive definite problems, with features up to six orders of magnitude apart, to
3e-11 of the objective, and gives the same point from any start; the box-and-sum projection replica agrees with
bisection on its multiplier on 20,000 problems at scales up to `10^60` apart; `lincon`'s projection, `shrink`'s two
intensities and fourth-moment recursion, `influence`'s Cook's distance and DFBETAS, `family`'s weights and deviances and
`root`'s ITP step are each their definition. The weak part is the new robust standard errors. Beside `constraints`
they are the unconstrained fit's (39% too large on one slope in a three-feature example); the leverage that HC0 to HC2
divide by is the one that holds when the weights are inverse variances, so under decay all three read low (0.77, 0.83
and 0.92 of the true variance at a half-life of 20); the test that guards the leverage's rank compares the features'
units, so the three are null on every row when two features are 12 orders apart; `se_coef_hc0` is one number without
`robust_se_types` and another with `["hc0"]`; and the oracle test cannot tell the four apart. The CHANGELOG and PLAN
512 also report three kinds of standard error (`huber`'s, `quantile`'s, cluster-robust) that the code does not have and
refuses by name. In the QP, a problem with more than one minimizer (a column with no spread, a duplicated column at
`ridge = 0`) returns the one nearest its start, which is the last fit in `ewridge` and zero in `gram.solve`, and the
three constrained surfaces treat a column with no spread three ways. A bounded fit's default readiness is a row count.
`oas` follows scikit-learn's form, which at two or three features shrinks more than the paper's and does worse than no
shrinkage.

## Findings

### M10-1 BUG: beside `constraints`, the robust standard errors are the unconstrained fit's
`crates/rheon-polars/src/spec/diagnostics.rs:449-455` (`has_robust_se`: every unbounded `ewridge` and every `rls`),
`:601-712` (`check_robust_se` names no `constraints`), `crates/rheon-polars/src/checks.rs:384-392`, `:557-580`,
`crates/rheon-core/src/sandwich.rs:660-680`, `:718-800`; the claim at `python/rheon/_spec.py:1701-1711` ("Standard
errors, `error_inflation` and `support_coef` use the constrained covariance").

What is wrong. `se_coef` is projected through `ConstraintProj` (`H_c⁻¹ = H⁻¹ − H⁻¹Cᵀ(CH⁻¹Cᵀ)⁻¹CH⁻¹`). The sandwich is
not: it forms `B⁻¹ M B⁻¹` from its own bread and the residuals of the constrained fit, with no projection, and
`emit_robust_se` is accepted beside `constraints`. HC1's `p` (`sandwich.rs:684-701`) is the unconstrained count too.

Failure. `rp.spec.ewridge(..., constraints=([[1, 1, 1]], [1.0]), emit_se_coef=True, emit_robust_se=True)` on 400 rows of
three features with a spread that moves with the first feature (`robust_constrained.py`): the constrained
coefficients' spread over 4,000 redraws of the noise is `[0.0579, 0.0632, 0.0528, 0.0509]`; the unprojected sandwich,
which is what is emitted, reads `[0.0572, 0.0878, 0.0572, 0.0550]` (root mean variance over 2,000 draws), 39% above on
the first slope; the projected one `P V Pᵀ` reads `[0.0573, 0.0636, 0.0523, 0.0508]`. A t-statistic from `se_coef_hc0`
is 28% too small there, and `se_coef` and `se_coef_hc0` describe two different estimators on one row.

First principles. The constrained estimator is `β_c = P β_u + const`, `P = I − B⁻¹Rᵀ(R B⁻¹Rᵀ)⁻¹R`, so its covariance is
`P (B⁻¹ M B⁻¹) Pᵀ`, and along `R`'s rows it is exactly 0.

Fix. Project the sandwich's covariance through the fit's `ConstraintProj` (or `P` built from the sandwich's own bread)
before the diagonal is read, use `p − q` in HC1, and test against the spread of a constrained refit; or refuse
`emit_robust_se` beside `constraints` by name until then.

### M10-2 BUG: the leverage's rank test compares the features' units, so `hc0`, `hc1` and `hc2` are null for good on features 12 orders apart
`crates/rheon-core/src/sandwich.rs:305-332` (`prefold_leverage`, the test at `:323`), read at `:571-575`, reported at
`:684-708` (`meat_folded > 0`).

What is wrong. `prefold_leverage` returns `None` where the smallest diagonal entry of the bread's Cholesky factor `R_b`
is at most `1e-12` of the largest. `R_b`'s diagonal is each column's residual scale, `sqrt(W)` times the feature's
spread given the columns before it, so the ratio is the ratio of the features' spreads, whatever their collinearity.
On `None` the row is left out of `meat_hc0` and `meat_hc2` and `meat_folded` does not move.

Failure. Two independent features with spreads `1e9` and `1e-5` (a day's notional beside a one-minute return): the
ratio of the diagonals is `9.8e-15` and all 1,997 of 1,997 rows return `None`; at `1e6` and `1e-7`, `1.0e-13` and the
same; at `1e4` and `1e-4`, `1.0e-8` and none (*replica*, `hc_sim.py`). So `robust_se_types=["hc0", "hc1", "hc2",
"hc3"]` writes `se_coef_hc3` and leaves `se_coef_hc0`, `_hc1` and `_hc2` null on every row, with no reason given. That `se_coef_hc3` is still written is read from the code, not run: the main covariance takes
a plain Cholesky factorization of the same bread (`factorize_kept`, first rung), whose pivots' signs do not depend on
the columns' units.

First principles. A rank test must not move when a feature is rescaled. `solve_definite_in` already states the
unit-free form: the pivot of the matrix scaled to a unit diagonal, `R_ii² / B_ii`, against a floor.

Fix. Compare `R_ii²` with the bread's own `B_ii` (the full bread is in `self.bread`), or scale `z` by `1/sqrt(B_ii)`
before the solve. Test both sides of the floor at two feature scales 15 orders apart.

### M10-3 DOC: the CHANGELOG and PLAN 512 report three kinds of standard error the code does not have
`CHANGELOG.md:707-708`; `docs/PLAN.md:2013`; against `crates/rheon-polars/src/spec/diagnostics.rs:449-455`, `:603-640`.

What is wrong. The entry says the release "also adds M-estimator sandwich SEs for `huber`, Hall-Sheather
kernel-density robust SEs for `quantile`, and ordered cluster-robust SEs (`robust_se_lags` / cluster support),
verified against `statsmodels`", and PLAN 512 is ticked with the same list. `has_robust_se` is true for `ewridge` and
`rls` alone; `check_robust_se` refuses `huber` and `quantile` with "a robust fit weighs each row by its loss, not as
least squares does"; no file under `crates/`, `python/` or `tests/` holds the words Hall, Sheather or cluster-robust.
In the same entry: the field is called `robust_se_coef` (the fields are `se_coef_hc0` to `se_coef_hc3`); HC2 and HC3
are said to be "clipped away from singular leverages" (nothing is clipped: a row whose leverage is not read is left
out, M10-2); and the default is given as `["hc0"]` (M10-4).

Failure. A reader of the release notes writes `rp.spec.huber(..., emit_robust_se=True)` and is refused with a reason
that says the feature is not possible.

Fix. Strike the three claims and reopen 512's unbuilt parts in the plan (or build them); correct the field name, the
clipping and the default in the entry.

### M10-4 PRINCIPLE: `se_coef_hc0` is two quantities, and the documented default changes the numbers when it is written out
`crates/rheon-polars/src/spec/diagnostics.rs:527-548`, `crates/rheon-polars/src/bank/fields.rs:911-935`,
`crates/rheon-polars/src/stream.rs:5619-5637`, `crates/rheon-core/src/sandwich.rs:100-110`; `docs/DIAGNOSTICS.md:758`,
`:763-765`; `CHANGELOG.md:708`; `tests/test_robust_se_types.py:71-81`.

What is wrong. Without `robust_se_types`, `se_coef_hc0` is the sandwich with the meat `Σ ω² e² z zᵀ` of the raw
out-of-sample residual, the quantity `RobustSeType::Hc3` now names. With `robust_se_types=["hc0"]`, `se_coef_hc0` is
the sandwich with `(e / (1 + g))²`. The test holds the first equal to `se_coef_hc3` to the bit.

Failure. A user reads "default `["hc0"]`" in the CHANGELOG, adds `robust_se_types=["hc0"]` to make the default
explicit, and every `se_coef_hc0` falls (to 0.70 of its variance at a half-life of 20 and three features, the ratio of
`hc0` to `hc3` in M10-5's table), with the same column name and no notice. Two banks' `se_coef_hc0` columns cannot be
compared without their specs.

First principles. A column name is one quantity. The 2.0.0 column holds the out-of-sample meat, which the release's own
taxonomy calls `hc3`.

Fix. Either the new taxonomy keeps 2.0.0's meaning (the name `hc0` stays the out-of-sample meat everywhere, and the
leverage-adjusted members take other names), or the legacy column is renamed `se_coef_hc3` with `se_coef_hc0` kept one
release as a deprecated alias of it. Which name moves costs 2.0.0 compatibility either way and is the user's to pick;
that one of them must move is not. M10-5 bears on it: if the adjustments are redefined there, the collision goes with
them.

### M10-5 PRINCIPLE: the leverage HC0 to HC2 divide by is not the fit's under decay, so all three read low; the fit's own error inflation is the unbiased divisor
`crates/rheon-core/src/sandwich.rs:100-110` (the definitions), `:553-600` (the fold), `:684-708` (HC1's factor);
`python/rheon/spec.py:691-697`; `docs/DIAGNOSTICS.md:759`.

What is wrong. With `g = w zᵀ(λB)⁻¹z`, the in-sample residual of the every-row, unpenalized weighted fit is `e / (1 +
g)`: that is algebra, and the code has it right. What HC2 needs is statistics: `E[e²] = σ²(1 + g)`, which holds only
when a row's weight is the inverse of its noise variance. Decay weights are not: with one noise variance for every
row, `Var(β̂) = σ² G⁻¹ G₂ G⁻¹` (`G₂` the Gram at squared weights), so `E[e²] = σ²(1 + g₂)`, `g₂ = zᵀG⁻¹G₂G⁻¹z ≈ g · Q/W`,
about `g/2` under exponential weights. Dividing by `1 + g` therefore leaves HC2 low by about `p / n_kish`, HC0 low by
about `3p / n_kish`, and HC1's `n / (n − p)` at Kish's `n` gives back one `p / n_kish` of that. The leverage is also
the sandwich's own bread's, at `robust_se_half_life`, which need not be the fit's half-life, and is an exponential
stand-in under `window_size`; and the fit whose residual it corrects is solved on a cadence, with its ridge.

Failure. An every-row unpenalized EW fit, intercept and three features, one noise variance, 300 rows, three seeds of
4,000 streams (*replica*, `hc_sim3.out`): mean estimated variance over the true variance of the final coefficients:

| fit half-life | sandwich half-life | `hc0` | `hc1` | `hc2` | `hc3` | `e² / (1 + g₂)` |
|---|---|---|---|---|---|---|
| 20 | 20 | 0.773 | 0.831 | 0.918 | 1.100 | 1.006 |
| none | 20 | 0.724 | 0.778 | 0.857 | 1.023 | 1.005 |

So at a half-life of 20 the standard error from `hc0` is 12% low and from `hc2` 4% low, and beside a fit with no decay
the three "corrected" members are further from the truth (0.72 to 0.86) than the uncorrected 2.0.0 one (1.02).

First principles. The meat needs each row's noise variance. The out-of-sample residual carries it times `1 + h`, `h`
the prediction's own estimation variance over the noise, under the fit as it actually is: its weights, ridge, window
and solve cadence. That number is the model's `error_inflation² = 1 + h` (`ewridge`'s is the leverage over Kish's
size, `rls`'s and `kalman`'s their own). `e² / error_inflation²` is unbiased for the meat where the inflation is, and
needs no second Cholesky factor.

Fix. Define the adjusted meat as `ω² e² / error_inflation²` from the model's own row inflation (the stream already
reads it for `emit_influence`), drop `bread_r`, its `O(p²)` Givens step and `p(p+1)/2` numbers a slot; keep the
out-of-sample meat as the conservative member. If HC0 and HC1 stay, say in the docstring that they read low under
decay and by how much, and take HC1's factor from the accumulated leverages (`Σω² / Σω²(1 − h_t)`, which is `n / (n −
p)` on the final fit at unit weights) instead of Kish's `n`. Hold the result to a Monte Carlo of the coefficients'
true spread at a short half-life, where the members differ.

### M10-6 PRINCIPLE: where the QP has more than one minimizer it returns the one nearest its start, and a column with no spread is treated three ways
`crates/rheon-core/src/qp.rs:1379-1424` (the minimum-norm *step*), `:404-433` (a column with no usable variance: zero
row, zero column, no ridge, no pull to `coef_prior`), `:437-450` (its weight in the sum stays 1);
`crates/rheon-core/src/ewridge/bounded.rs:39`, `:63`, `:116` (the start is the last fit);
`crates/rheon-core/src/gramfit/qp.rs:55-66` (the start is the projection of zero); `qp_tests.rs:228-249` (pins the
slack on the constant column); `crates/rheon-core/src/ewridge.rs:2932-2965` and `:2974` (linear constraints drop the
column and constrain the rest); `python/rheon/gram.py:1400-1402` ("matches `ewridge` to the bit");
`crates/rheon-core/src/ewridge/unread.rs:78-93` (item 6: "Two things").

What is wrong. On a reduced Hessian that is singular the subproblem takes the pseudoinverse step from the current
iterate, so the component of the answer in the null space is the start's. With positive definite problems the
replica's answer is the same from every start (0 of 3,000); with singular ones it differs between two random starts in
952 of 3,000 (`qp_fuzz2.py`), each answer satisfying the KKT conditions. The start is `self.beta` in `ewridge` and
`clamp(0)` in `gram.solve`. On a fixed null space the two agree (`qp_warm_chain.py`: a duplicated column, 55 solves in
a chain against one cold solve, equal to 2e-16), because every step leaves the null component where the first
projection put it. They part when the null space changes: a column whose spread leaves the fit.

Failure. Two forecasts combined with `rp.spec.ewridge(..., standardize=True, coef_min=0.0, coef_sum=1.0)`, one of them
constant since the first row (its variance is exactly 0, as `variance_is_usable`'s own account says) and the other with
a least-squares slope of 0.3: the weights read `(0.7, 0.3)`, 0.7 on the forecast no row has seen move, which is what
`qp_tests`' case 3 pins. `constraints=([[1, 1]], [1.0])`, the same constraint written the other way, drops the column
under `standardize=True` and reads `(0, 1)`. The first row the constant forecast moves, the bounded fit's prediction
moves by 0.7 of it. Without the sum (`coef_min=0.0` alone) the constant column keeps the start's value: 0 from a cold
start, and, where a column's variance reads as unusable only later (a `window_size` that has slid past its last move
and whose difference of sums is not above 0; not run here), the last coefficient fitted in `ewridge` against 0 in
`rheon.gram.solve` on the same Gram and 0 in the unbounded fit ("dropped (coefficient 0)").

First principles. A fit is a function of the moments it is solved from, and one constraint has one meaning on every
surface. A coefficient no row estimates is not the optimizer's to choose, nor the place to put a constraint's slack:
the library's rule elsewhere is that such a column takes no coefficient and the rest are fitted without it.

Fix. In `solve_ridge_qp`, fix a column with no usable variance at the point of its box nearest 0 (its `coef_prior`
where given) and solve the rest with the sum reduced by it, as the linear constraints do. For the remaining singular
case (collinear columns at `ridge = 0`), make the answer the start's no longer: solve from the projection of zero
whenever the first factorization fails, or add the unconstrained path's first jitter, and report the solve through
`ill_conditioned` as the unbounded fit does. Then `gram.solve`'s "to the bit" holds on every Gram, and `unread`'s
item 6 needs no third case. Change `qp_tests`' case 3 to the new answer and add the parity test on a singular Gram.

### M10-7 PRINCIPLE (552): a bounded fit's default readiness is one row per unknown
`crates/rheon-polars/src/spec.rs:3460-3466`, `:3505-3511`; `crates/rheon-polars/src/spec/readiness.rs:55-66`;
`docs/MODELS.md:694-696`; `python/rheon/_spec.py:1738-1739`.

What is wrong. With `coef_min`, `coef_max` or `coef_sum` set, `max_error_inflation` is switched off and refused, and
the gate falls to `min_weight = k + fit_intercept`: a row count, at which an unpenalized fit interpolates its rows.
The unbounded `ewridge` left that floor for the noise gate because the count does not say when the fit is usable.

Failure. `rp.spec.ewridge(features=20 columns, coef_min=0.0)`: predictions start on the row the weight reaches 21, from
a fit with no residual degree of freedom wherever no bound binds, where the same spec without `coef_min` waits until
the estimation variance is no larger than the noise.

First principles. The bounded fit is the projection of the unbounded one onto a convex set in the Gram's metric, and a
projection onto a convex set that holds the truth never moves a point further from it: `‖β_c − β*‖_H ≤ ‖β_u − β*‖_H`.
So the unbounded fit's error inflation bounds the bounded fit's estimation error, and the noise gate stays valid, on
the conservative side.

Fix. Keep `max_error_inflation` (default `sqrt(2)`) for a bounded fit, read from the unbounded system on the same
moments, which costs the factorization the bounded path skips today; state that cost with the change (a `k × k`
Cholesky per solve). Where that cost is refused, gate on the condition the solver already knows, whether the reduced
Hessian was positive definite, not on a count.

### M10-8 PRINCIPLE: `oas` is scikit-learn's form, which at two and three features does worse than no shrinkage
`crates/rheon-core/src/shrink.rs:21-24`, `:183-201`; `shrink/tests.rs:136-147`.

What is wrong. Chen, Wiesel, Eldar and Hero's Eq. 23 is `min(((1 − 2/p) tr S² + tr² S) / ((n + 1 − 2/p)(tr S² − tr²
S / p)), 1)`. The code computes scikit-learn's `(tr S² + tr² S) / ((n + 1)(tr S² − tr² S / p))`, and the module says
the difference is `O(1/p)`. At `p = 2` the paper's first term is 0 and scikit-learn's is the whole of `tr S²`.

Failure. Gaussian rows, a covariance with unequal variances and a correlation of 0.7 between neighbours, 4,000 draws
(`oas_check.py`, scikit-learn 1.9.1):

| `p` | `n` | mean intensity, paper | scikit-learn's form | Frobenius risk over the sample covariance's, paper | scikit-learn's form |
|---|---|---|---|---|---|
| 2 | 20 | 0.193 | 0.321 | 0.997 | 1.096 |
| 2 | 100 | 0.036 | 0.063 | 0.999 | 1.021 |
| 3 | 30 | 0.124 | 0.165 | 0.980 | 1.004 |
| 5 | 30 | 0.132 | 0.151 | 0.952 | 0.958 |
| 20 | 30 | 0.211 | 0.215 | 0.851 | 0.851 |

An `ew_cov` over two series with `shrinkage="oas"` is further from the truth than the same spec without shrinkage.

First principles. The estimator's name is the paper's result, the limit of its iteration (Eqs. 21 and 22).
scikit-learn's documentation says it drops the terms because they vanish at large `p`; this library's covariances are
mostly of a few columns.

Fix. Compute Eq. 23. Hold it in Rust to the paper's iteration run to its fixed point (no shared arithmetic) and in
Python to scikit-learn at `p ≥ 20` within the stated `2/p`, and say in the docstring that scikit-learn's `OAS` differs
by those terms.

### M10-9 BUG: Cook's distance divides by the unconstrained parameter count beside `constraints`
`crates/rheon-polars/src/checks.rs:753-757`; `crates/rheon-core/src/influence.rs:109-133`. (The M9 reviewer's pointer;
M9-1 has the leverage's side of it.)

What is wrong. `k_slot` is the slot's features plus the intercept. Under `q` linear equality constraints the fit has
`k_slot − q` free coefficients, and Cook's distance is the move of the fitted values over `(k − q) s²`.

Failure. `constraints=([[1, 1, 1]], [1.0])` with an intercept: every `cooks_distance` is 3/4 of its value (`p = 4`
where the fit has 3), before M9-1's projected leverage is counted.

Fix. Pass `k_slot − q` (the spec's `constraints` row count) with M9-1's projected leverage, and hold both to a
constrained leave-one-out refit.

### M10-10 TEST: the statsmodels grid cannot tell `hc0` from `hc3`
`tests/test_robust_se_types.py:286-327`; `oracles.toml:7728-7750`.

What is wrong. On the test's own 50 frames (3,000 rows, 3 features) statsmodels' HC0 and HC3 standard errors differ by
at most 0.44% (`hc_oracle_power.py`). The ledger's recorded gaps to statsmodels are 1.3% to 2.9% and the bound is 5%.
Any of the four meats passes as any other. The other check, `test_hc0_to_hc3_exact_recursion_and_ordering`, replays the
Rust recursion in numpy, so it holds the code to itself.

Fix. A frame where the members differ by more than the bound: about 40 rows a coefficient at high leverage, no decay,
every-row solves, where statsmodels' HC0 and HC3 are tens of percent apart; and a Monte Carlo of the coefficients' true
spread under decay (M10-5), where statsmodels has no member to compare.

### M10-11 BUG: on a nearly singular reduced Hessian the QP can run to its iteration cap at the optimum
`crates/rheon-core/src/qp.rs:693`, `:855-878`, `:1386-1424`; counted at `ewridge/bounded.rs:78-81`, `:131-132`.

What is wrong. The stop asks for a step below `1e-12 (1 + ‖y‖)`. On the pseudoinverse path an eigenvalue just above
`eig_tol` divides the gradient's rounding, so the step never falls below the stop though the KKT conditions hold.

Failure. *Replica*, `qp_case.py`, seed 14 trial 1051 (six variables, eigenvalues from `1e-16` to `1.4e6`): 200
iterations, status `MaxIter`, stationarity residual `2.5e-13` against `|c|` of 847, objective equal to the exact one to
16 digits. In `ewridge` that is one `solve_failures` on every solve and 200 Jacobi decompositions a solve, for a fit
that is right. 1 of 1,500 singular problems with mixed scales; 0 of 3,000 positive definite ones.

Fix. On the pseudoinverse path stop on the KKT residual (stationarity on the free set, the multipliers' signs), which
the loop has in hand, not on the step's size.

### M10-12 TEST: weighted Cook's distance and DFBETAS are held only to a sign; the thresholds new to the part have one side
`tests/test_specification_influence_ext.py:203-236`; `crates/rheon-core/src/influence.rs:87-181` (no unit test of
`update_weighted`, `cooks_distance` or `dfbetas_into`); `crates/rheon-core/src/sandwich.rs:323`, `:571`, `:697`;
`crates/rheon-core/src/lincon.rs:131`, `:440`.

What is wrong. The docstring of the Python test says the weighted, decayed case matches statsmodels; the assertions
are that Cook's distance is finite and not negative and that the DFBETAS signs agree. A factor of the row's weight or
of `1 + h` would pass (M10-14 is such a factor, in the docs). Untested on either side: `prefold_leverage`'s `1e-12`
floor (M10-2), HC1's `n > p`, `orthonormalize_whitened`'s pivot floor of `1e-12`, and `row_rank_unit`'s tolerance (only
exactly dependent rows are tried).

Fix. Hold the weighted case to the definition replayed from the rows (the recursion `RSS' = λ RSS + w e² / (1 + h)` and
the downdated inverse), with weights whose mean is not 1; add each threshold's two sides.

### M10-13 TEST: missing cases for the constrained fits
`tests/test_linear_constraints.py`; `crates/rheon-core/src/ewridge/bounded_tests.rs:206-238`, `:313-396`;
`crates/rheon-core/src/qp_tests.rs`.

- `constraints` under `window_size` (the CHANGELOG says "compatible with decay, windows"): no test.
- A constraint row over one dropped and one kept column under `standardize=True` (M10-6's `(0, 1)`): only the row
  wholly on a dropped column is tested.
- `gram_qp_solve_matches_ewridge_to_the_bit` runs at `ridge` of `1e-4` and `0.2` only; the collinear test beside it
  checks feasibility, not the parity the docstring states.
- `emit_robust_se` beside `constraints` (M10-1) and `emit_cooks_distance` beside `constraints` (M10-9).
- `solve_qp` from a start off the sum by the validation's slack (`1e-12`), with every coupled variable pinned.

### M10-14 DOC: Cook's distance's formula, its state and the zero-weight row
`python/rheon/spec.py:1152-1158`; `docs/DIAGNOSTICS.md:1023-1026`; `crates/rheon-core/src/influence.rs:104-108`;
`crates/rheon-polars/src/checks.rs:745`, `:777`.

- The docs give `(v² / (p s²)) · (h / (1 + h))` two entries after defining `v` as the recursive residual `e / sqrt(1 +
  h)`. The code, and Cook's definition, is `w e² h / ((1 + h) p s²)`, which is `v² h / (p s²)` in that `v`: the docs'
  form is smaller by `1 + h`.
- "adding zero bytes to state": `influence_w` is a second pair of sums a slot, 16 bytes.
- The core docstring says `None` on a zero-weight row; the stream passes weight 1 for one, so the row is scored as a
  unit-weight candidate. That is the right reading of a row that is predicted and not learned, and neither doc says
  it.
- `s²` is `Σ ω v² / Σ ω`, the spread of a unit-weight row under importance weights; statsmodels' WLS divides the same
  sum by `n − k`. Say which, since the two differ by the mean weight and, under decay, by the weight sum over the row
  count.

### M10-15 PRINCIPLE: the log link's clip at `±30` is a property of the units, and a mean past it is fitted at the edge with no reason
`crates/rheon-core/src/family.rs:39-45`, `:54-56`, `:369-387`. (`glm.rs:1545-1548` states the consequence; M8 owns the
model's side.)

What is wrong. Poisson, Gamma and Tweedie under the log link are scale families: multiplying the target by `c` should
move the intercept by `ln c` and nothing else. The clip makes `e^30 ≈ 1.07e13` the largest mean and `9.4e-14` the
smallest. The same file's inverse and power links withhold where the link gives no mean "rather than clamp it".

Failure. A Gamma fit of a traded notional in won or yen with a mean of `4e14`: every prediction is `1.07e13`, 37 times
low, and no `withheld_reason` says why.

Fix. Either hold the clip to what the doubles need (the Gram's weight `μ` or `μ^(2−p)` overflowing, not 30) or, at
the least, withhold with a reason where the fitted `η` sits on the clip. For the logit `±30` is `1e-13` from a
probability's bound and costs nothing.

### M10-16 DOC: two statements about allocation no longer hold
`crates/rheon-core/src/sandwich.rs:514` ("a row allocates nothing once the ring is full") against `:559` and
`:326` (`z_act` and `tmp`, a `Vec` each a row under `robust_se_types`); `crates/rheon-core/src/qp.rs:55-56` ("avoiding
per-solve heap allocations") against `:1308-1440` (the singular path allocates a dozen vectors a call). Correct the
text, or move the two row buffers into the thread's `ROW` scratch.

## Checked and found sound

- `solve_qp` reads only the lower triangle of its matrix (the M9 reviewer's question): the validation (`qp.rs:536`),
  the equilibration (`:561`, `:590-606`), `kkt_residuals` (`:204`) and `solve_ridge_qp`'s two copies (`:345-349`,
  `:411-419`) each read `(i, j)` with `j ≤ i` and mirror it; nothing reads the callers' upper triangle.
- The active-set method on positive definite problems: the multipliers' signs (`λ_lo = g − μa`, `λ_hi = μa − g`), the
  paired release at a vertex of the sum (the direction leaves both bounds, derived), the Schur step for the sum, the
  Householder null-space basis, the Jacobi rotations (Numerical Recipes' form), Bland's switch. *Replica* against
  exhaustive enumeration: 3,000 problems, 1 to 6 variables, simplex, non-negative, box, box with a sum and mixed
  infinite bounds, feature scales `1e-3` to `1e3`, `ridge` 0, `1e-6`, `1e-2`: every status converged, worst objective
  gap `2.6e-11` of scale, the same point from two starts in all.
- SciPy's SLSQP is not a judge on these problems at mixed scales: against it the replica read as worse in
  79 of 3,000 (`qp_fuzz.py`); the three checked by enumeration were the replica's to 15 digits (`qp_exact.py`), and
  the enumeration's own 3,000 found no gap. `test_ewridge_bounds.py` polishes SLSQP
  and checks KKT, which is the right guard.
- `solve_ridge_qp`: the prior enters as `ridge · c0` raw and `ridge · c0 · s` standardized; bounds and the sum's weights
  scale as `lo · s`, `1/s`; the overflow guard; the final clamp.
- `Constraint::project`, `project_in_units`, `project_by_groups`, `project_group`: KKT `c_i = clamp(v_i − ν / s_i²)`.
  *Replica* against bisection on `ν`: 20,000 problems, 1 to 7 coordinates, a third of the bounds infinite, scales
  within `10^±1` to `10^±30`: worst coordinate difference `1.8e-15` relative, worst miss of the sum `2.5e-15`.
  `validate`'s slack and its messages.
- `lincon`: `x_c`, `H_c⁻¹ = L⁻ᵀ(I − WWᵀ)L⁻¹`, `project_solution` and `oblique_proj_diag` (`CᵀM⁻¹CH⁻¹`'s diagonal)
  derived term by term; `system_constraint_matrix`'s `R / s`; `rls` keeps the unconstrained `(R, u)` and projects at
  the read, so the recursion is not bent; the packed triangular solves.
- `shrink`: Ledoit and Wolf's `δ`, `β` are scikit-learn's and the paper's; `t'` and `f'` re-derived from `|z − u|²(z −
  u)` and `|z − u|⁴` with `E z = 0`; a zero-weight row returns before any arithmetic; Kish's size for `n` is the
  variance of a weighted mean; `shrink_into`; `is_psd`.
- `sandwich`'s new code otherwise: `givens_fold_upper` is `R'ᵀR' = λRᵀR + zzᵀ`; `g` reads the factor before the row's
  decay and divides by `λ`; `h = g/(1+g)`, `e_in = e/(1+g)` (Sherman-Morrison); `age` decays `bread_r` by `sqrt(λ)` and
  the meats by `λ²`; `wald`'s frame change `(T⁻¹d)ᵀV_c⁻¹(T⁻¹d)`; `variants` is the struct's last field and skipped when
  absent, so a 2.0.0 state's bytes do not move; `bank_robust_se_types` freezes the new form.
- `influence`: Cook's distance `w e² h / ((1 + h) k s²)` and DFBETAS `(G⁻¹x)_j w e / ((1 + h) s_(i) sqrt(G⁻¹_jj − w
  (G⁻¹x)_j² / (1 + h)))` from the classical definitions and the rank-one downdate; the full-fit `s²` for Cook's and the
  external one for DFBETAS; overflow guards.
- `family`: each closed form of `W` and `z` against `1/(g'² V)`; the four deviances; the Tweedie power link's inverse;
  supports; `LibmMath` beside `StdMath`.
- `root`: the ITP step against Oliveira and Takahashi (`κ₁ = 0.2/(hi − lo)`, `κ₂ = 2`, `n₀ = 1`), the bracket bound
  `ε·2^(n_max − j)`, `classify`'s verdicts, the certificate; no row count, no state.
- Hard rule 3: `ewridge` solves only inside `update`, on a schedule counted in rows, and the QP's start is the saved
  `beta`, so a bounded fit is the same in any chunking and across a save. Rule 5: `EwRidgeCfg`'s chain 19 to 25 writes
  `constraints`, `evidence`, `constraint` in the order they are read.
- Lens 7: `QpWork` is scratch, at most `k²` a buffer and trimmed; `Sandwich`'s variants are `p(p+1)/2 + 2d²` numbers and
  counted by `state_bytes`; `Fourth` is `p + 1` numbers; `Influence` two; `LinearConstraints` `q(k + 1)` in the
  config.
- No plan, task or record reference in the Python text for `coef_min`, `coef_sum`, `constraints`, `robust_se_types`,
  `emit_cooks_distance`, `emit_dfbetas`, nor in `validate`'s messages in `constraint.rs`, `lincon.rs`, `shrink.rs`,
  `family.rs`.

## Pointers for later parts

- X3: the robust standard errors' byte cap is enforced only where `robust_se_types` or `max_state_bytes` is set
  (`spec/diagnostics.rs:574-578`); `emit_robust_se=True` alone at 1,000 features and 50 lags holds 416 MB a slot
  unchecked.
- X2: M10-7, and `sandwich.rs:571`'s `folded >= p`, which is a necessary condition read before the pivot test, not a
  tuned count.
- X4: `CHANGELOG.md:708` (M10-3); `python/rheon/gram.py:1620`, a private helper named `_parmax_ses`.
- M11: `shrink`'s callers were not read: whether `Fourth` is kept under `ew_cov`'s `window_size`, and what an
  intensity of NaN (Kish's size unknown) writes.
- M8: M10-15.
- P3: `emit_robust_se` beside `constraints` (M10-1) belongs with M9-1's list of flags not refused there.
