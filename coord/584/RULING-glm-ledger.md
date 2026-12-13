# RULING: glm's two failing ledger groups (584, B1c)

Decided 2026-12-01 for the user ("take the answer without me"). Read-only: no build, no edit of a tracked file.

**What the numbers are.** Three kinds, marked where they appear:

- *wheel*: the branch's own built module, `.claude/slots/3/python/rheon/_rheon.abi3.so` (22:32, newer than every
  glm source at b6ebef9b4), run through the tests' own harness. *base wheel*: slot 4's module (fix-584-B4, whose
  `glm.rs`, `glm/` and `family.rs` have no diff against 3d174eac1), the arithmetic before B1.
- *replica*: numpy re-implementations of the Rust recursion in `glm-ruling-evidence/replica.py`, `replica2.py`,
  `e6_binomial.py`, and the test file's own `longhand`. Each was first held to the wheel on the same streams:
  1e-13 or better on the consistency cuts, 3e-11 to 5e-9 on the decayed cases, 2e-15 on the no-refit path, 9e-16 on
  the binomial. A replica number for the *proposed* arithmetic is a prediction, not a build's number.
- *derived*: algebra, said so.

Everything is in `.claude/coord/584/glm-ruling-evidence/` (`e*.py` with its `.out`).

## Summary

| item | decision | in one line |
|---|---|---|
| 1. `convergence.glm` consistency | **(b) fix** | Score each Poisson and binomial row against the mean expected under the fit's own uncertainty (a second-order term, free a row). It removes the bias; all nine cases of the group then read 9% to 50% *under* the old ledger. |
| 2. `canonical_links` nulls | **(c) the measure is wrong** | Every extra null on `outlier_at_row_30` is a row the old build withheld entirely; the count starts at the first prediction, so predicting 3,757 more rows reads as worse. Count the whole stream's unpredicted rows; no model change, no raise. |

Three things the question did not ask and the coordinator needs (section 3): two more values of the same group
that pass the Mac's 5% and will fail CI's 2%; `consistency_at_32000` likewise (item 1 fixes it); and a defect
older than B1, found while reading the null rows: under the inverse link one far target collapses the fit for the
rest of the stream on 5 of 20 seeds, and the grid's unit hides it.

---

## 1. `convergence.glm` `consistency_at_2000` / `_8000` (and `_32000`)

### Decision: (b). The recursion takes its second-order term; no raise.

### The fixer's claims, checked

All confirmed, with one correction to the form of the bias.

| claim | finding |
|---|---|
| all of it is 335703345's unpenalized intercept | Confirmed two ways. *Base wheel* reads the ledger: 0.0135284 / 0.00369078 / 0.00130072 / 0.000417268 at 500 / 2,000 / 8,000 / 32,000 (ledger 0.0135284 / 0.00364724 / 0.00128203 / 0.000417268). And the branch's recursion with `R` put back on the intercept in every solve (*replica*) reads 0.00368991 / 0.00130016 / 0.000417154. |
| "+1.8/n at 2,000 rows" | Right at 2,000 and not of the form `c/n`. The intercept's mean signed gap to statsmodels, times `n`: 1.84, 2.88, 4.24 at 2,000 / 8,000 / 32,000 (*wheel*, 50 seeds); 1.844 ± 0.025 and 3.026 ± 0.037 over 2,000 seeds (*replica*). It is `k/(2 μ̄) · ln(n/n₀)/n`: `k = 3` coefficients, `μ̄ = 1.707` the stream's mean, `n₀ = 256` the refit's commit row, which gives 1.81, 3.02 and 4.24. |
| the old ridge cancelled part of it | Confirmed to the digit. Base's same statistic is 1.537, 2.569, 3.93: lower by 0.305, 0.308, 0.31, and the old ridge's pull is `R β₀/(μ̄ n) = 0.293/n`, toward 0, against a positive bias on a stream whose intercept is +0.5. |
| distance to the truth unchanged | Confirmed: mean of the worst coefficient's distance 0.02592 (branch) against 0.02589 (base) at 2,000. |
| better at intercept −0.5 | Confirmed on both wheels: worst 0.00428 / 0.00203 / 0.00099 (branch) against 0.00470 / 0.00231 / 0.00103 (base). |

So the old ledger value was one error hiding part of another, and which way it hid depended on the sign of the
stream's intercept. A raise would be honest. It is not the best answer, because the remaining error has a cause
that can be removed.

### Where the bias comes from (derived, then measured)

The recursion is one Fisher step a row with each row's curvature frozen at the fit that scored it. Write
`δ = x̃'(β_{t−1} − β*)` for the fit's error at the row and `S_t = G_t(β_t − β*)`. One row adds to `S`

```
x̃ [ W(δ) δ + (y − μ(δ)) μ'(δ)/V(δ) ]
```

whose expectation over `y`, expanded in `δ`, has no first-order term and a second-order one:

```
E[ΔS] = ½ x̃ W (μ''/μ') E[δ²] = ½ x̃ W (μ''/μ') v,      v = Var(x̃'β_{t−1})
```

The frozen weight is the cause: `W(δ)` and the working response move together (`E[e^δ δ] = v` under the log
link), so rows scored while the fit was high carry more weight. Summed, `v ≈ k/(i μ̄)` at row `i` gives the
`k ln(n/n₀)/(2 μ̄ n)` measured above. It is the term the second-order extended Kalman filter adds to its predicted
measurement, `½ μ''(η) v`, and the mirror image of the batch fit's own first-order bias (Cordeiro and McCullagh
1991: the same sum with each row's variance read at the final fit, opposite in sign), which is why it shows as a
gap to statsmodels.

Three facts about its size, all *wheel* or calibrated *replica*:

- **It is the whole gap on this stream.** The worst coefficient is the intercept on 48, 50 and 50 of 50 seeds at
  2,000 / 8,000 / 32,000 rows, always above statsmodels'.
- **It grows with the coefficients.** On the twenty-coefficient Poisson grid (`glum_twenty`) the gap to statsmodels
  is the intercept's on every seed and positive on every seed: 0.106 to 0.230 standard errors at 10,000 rows, 0.070
  to 0.126 at 100,000. Those are the ledger's `poisson_10000` / `poisson_100000` numbers (0.229, 0.126): the
  model's headline distance from the batch fit is this term.
- **It is on the no-refit path too.** Over `log_link_guard`'s 100 Poisson streams of 300 rows the intercept's
  signed gap averages +0.237 standard errors.

So the module docs' "a bias of order 1/n" and the registration's "the frozen weights' bias falls about as 1/n"
are not quite true: it is `ln(n)/n`, and `k` times larger than a reader would guess.

### Is removing it right?

Yes, for the library's own contract, with one caveat stated plainly.

- The model's stated target, and its oracle, is the likelihood's maximum. With the term the recursion tracks it
  without the `ln n`: the intercept's mean signed gap times `n` falls from 1.84 / 2.88 / 4.24 to 0.08 / −0.11 /
  0.01 (*replica*, 50 seeds), and to 0.066 ± 0.025 and 0.028 ± 0.037 over 2,000 seeds.
- A canonical-link fit's defining property is that fitted and observed totals agree. The frozen recursion breaks
  it by this term: at twenty coefficients the fitted total over the stream is 0.07% to 0.18% above the observed at
  10,000 rows; with the term, −0.01% to 0.09% (*replica*, 5 seeds).
- Caveat (*derived*, and consistent with the measurement that could resolve it). Against the *true* coefficients
  nothing is gained at three coefficients: the intercept's root mean square error is 0.017190 as built and 0.017192
  with the term, the batch fit's 0.017171 (2,000 seeds, 2,000 rows). The recursion's term and the batch fit's own
  bias have opposite signs, so under decay in the steady state the uncorrected recursion sits nearer the truth by
  `k ρ/(2 n_eff μ̄)`, 0.05 standard errors here. The term buys agreement with the batch fit and calibrated totals,
  not a smaller error against the truth. That is the right trade for a model whose docstring, oracle and every
  ledger case are the batch fit's.

### What the fix does to the ledger (replica, calibrated; a prediction until built)

`e15_final_form.out`, `e5_other_cases.out`. "of ledger" is worst / 95th over the ledger's values.

| case | as built | with the term | of ledger |
|---|---|---|---|
| `consistency_at_2000` | 0.00387246 / 0.00177728 | 0.00305155 / 0.00120001 | 0.837 / 0.734 |
| `consistency_at_8000` | 0.00134887 / 0.000639914 | 0.00116478 / 0.000298589 | 0.909 / 0.497 |
| `consistency_at_32000` | 0.000429849 / 0.000265844 | 0.000379723 / 0.000174993 | 0.910 / 0.690 |
| `break_level_at_12` | 0.00168963 / 0.00117282 | 0.00116317 / 0.000898004 | 0.695 / 0.775 |
| `break_regime_at_12` | 0.0301021 / 0.0240126 | 0.0246889 / 0.0184337 | 0.773 / 0.725 |
| `break_slope_at_12` | 0.00241012 / 0.00188619 | 0.00145574 / 0.00114201 | 0.602 / 0.613 |
| `start_200_at_3200` | 0.00512303 / 0.00322109 | 0.00362394 / 0.00290816 | 0.684 / 0.912 |
| `start_inf_at_32000` | 0.0346021 / 0.0338801 | 0.0344859 / 0.0337685 | 0.999 / 1.002 |
| `consistency_at_500` | 0.00452549 / 0.00406081 | unchanged (before most seeds' commit) | 0.335 / 0.536 |

The "as built" column is the wheel's, and the replica's to the digits shown. At intercept −0.5 the worst gap is
0.00354 / 0.00155 / 0.00069 with the term, 0.00428 / 0.00203 / 0.00099 as built, 0.00470 / 0.00231 / 0.00103 on
base. Elsewhere:

- `glum_twenty` Poisson: worst seed 0.215 → 0.105 standard errors at 10,000 rows, 0.108 → 0.0175 at 100,000
  (*replica*; here the replica is within 2.7e-4 of the wheel, not to rounding, so read these as sizes).
- `log_link_guard` Poisson (no refit, no cap): worst 0.904 → 0.828, 95th 0.578 → 0.416, median 0.193 → 0.113; the
  term is worse on 6 of 100 seeds.
- Binomial, `tests/convergence.py`'s logistic stream at 32,000 rows: worst 0.110 → 0.083 standard errors, 95th
  0.073 → 0.047; a rare-event stream (intercept −4) at 128,000: 0.319 → 0.261, 95th 0.163 → 0.108.

### Fix specification

**Scope.** `crates/rheon-core/src/glm.rs`, the Fisher-step path (`learn`), for the two families whose dispersion
is 1 by definition: Poisson (log) and binomial (logit). Gamma and Tweedie under the log link keep today's
arithmetic to the bit; the inverse and power links (`prox_learn`) are untouched. The refit, the level's wait and
start, the prediction, `resid` and `n_eff` are untouched.

**The term.** For a learned row of weight `w`, after the re-solve and with `G` decayed, in `learn`:

```
a' = (G_t + P)⁻¹ x̃                    the solve learn already makes, with x̃ as its right side in place of s x̃
q' = x̃'a'
q  = q'/(1 − c q'),   a = a'/(1 − c q')         the same before the row (Sherman-Morrison; c = w W)
v  = min( ρ_j · max(q − Σ_i P_i a_i², 0),  1/16 )
Δ  = ½ w μ''(η) v          μ'' = μ (Poisson);  μ (1 − μ)(1 − 2μ) (binomial)
s' = s − Δ                 the row's score
β_t = β_{t−1} + scale · s' · a'
```

- `q − Σ P a² = x̃'A G A x̃`, `A = (G + P)⁻¹`: the sampling variance of the penalized fit at the row. Where the
  penalty, not the rows, holds a direction (a category's first sighting) it is near 0, where `q` alone is large.
  `P` is the penalty as the solve used it (the intercept's hold included where `solve_held` fell back to it).
- The bound is `ADAPTIVE_H_CUT`, the library's own line for "determined" (a standard error of `η` of 1/4): past
  it the expansion describes nothing, and the term is held at its value there, so it is continuous and a row moves
  its own `η` by at most `1/32` on its account. Where `1 − c q'` is not above 0 or `v` is not a number, `v` is the
  bound (the limit as `q` grows).
- `ρ_j` carries decay: under a half-life `G⁻¹` overstates the fit's variance, since a row's weight in `G` is its
  decay and in the variance its decay squared. Keep per target `d2_j ← λ² d2_j + w` beside `w_target_j ← λ
  w_target_j + w`, aged on every row and added to on the rows that teach the target, as `w_target` is; `ρ_j =
  λ d2_j / w_target_j` from the values before the row (1 where `w_target_j` is 0). The row's own weight enters to
  the first power, not squared: the model's weights count rows (`freq_weights`), so `G⁻¹` is already the variance
  under them. Without decay `d2_j` and `w_target_j` are the same sums and `ρ_j` is 1 to the bit.
  Measured need (*replica*, `break_level`, intercept's mean signed gap times `n_eff`): +0.196 as built, −0.131
  with `ρ = 1` (over-corrected), +0.033 with `ρ`.
- **The exact upward step** reads the same row: under the Poisson pass `Target { y: y − Δ/w, .. }`, that is
  `y − ½ μ v`. An upward row is then one with `y − ½ μ v > μ`; its root is `guard_root`'s with that target. Do not
  pass the shifted target through `Family::takes` or `Family::working`: it can be below 0, and the support check is
  the raw target's. `exact`'s `qp` argument is now `q'` itself rather than `moved / s`.
- It applies on every Fisher-step row of the two families, waiting or not (the commit replaces what the waiting
  rows leave, and one rule is one code path). `max_step` and the waiting cap scale the whole move as today.
- State: `d2` is one number a target. It rides this branch's glm layout change (the branch already added
  `x_square` and `level`); regenerate the glm state and bank fixtures and goldens; no loader. Do not give the field
  a serde default that loads as 0, which would switch the term off silently.
- Add a `cfg(test)` switch beside `work.unguarded` that turns the term off, so the tests below can fail.

**Expected per-row cost** (not measured: no build was allowed). No new solve. Added: one dot product of length
`k` for `Σ P a²`, `k` multiplies to scale the step, two divides and a few flops, and one multiply-add a target for
`d2`: about `3k + 12` flops, against two Cholesky factorizations and four triangular solves a row today. Estimate:
under 5% at 3 coefficients and under 1% at 20. Measure it (`rheon-bench`'s glm cases against the branch before the
change) and state the number; if CI's instruction count passes its budget, that is a `[[raised]]` budget entry with
a CHANGELOG *Performance* line, as the exact step's was.

**Tests.**

1. Rust, in `glm/` (the mutants' view): `v` against `x̃'A G A x̃` formed by `crate::oracle` on a hand case; `ρ`
   exactly 1.0 without decay and equal to `Σ λ^{2a} w / Σ λ^a w` under one; the bound from both sides (a row with
   `v` just under 1/16 and one above); a penalty-held direction (`G_ee = 0`) giving `v` near 0; the first learned
   row (`q` infinite) taking the bound; a zero-weight row and a null target aging `d2` alike and moving nothing
   (rule 9); the term off under the switch reproducing today's step to the bit.
2. `tests/test_second_opinion_glm.py`: `longhand` takes the term for the Poisson (its `q` and `a` by
   `np.linalg.solve`, as it already forms `q`), and
   `test_the_recursion_is_the_familys_irls_step_row_by_row[poisson]` and `[binomial]` hold the row to statsmodels'
   step at the target `y − ½ μ'' v`. The Gamma and Tweedie cases must pass unchanged.
3. A new essentials test of the property itself: on `tests/convergence.py`'s Poisson stream, 20 seeds at 8,000
   rows, the intercept's mean signed gap to statsmodels times `n` is within a bound set from the measurement. The
   docstring records both sides: 2.88 before the term (50 seeds), −0.11 predicted with it, the seeds' spread 1.6.
4. Rerun every ledger group whose guard hash moves (`uv run python scripts/oracles.py rerun`): `convergence.glm`,
   `second_opinion_glm.glum_twenty`, `second_opinion_glm.log_link_guard`, and the binomial grids. Each should ask
   to tighten; CI's run writes the numbers.
5. Text: the module docs gain the term's section with its equations; `_spec_glm.py`'s Notes, MODELS.md's glm
   section, the registration's `limit` and the `CONSISTENCY` comment in `tests/test_convergence.py` state the bias
   as it is; the docstring's quoted gaps to the batch fit are re-measured for the Poisson; glm's CHANGELOG entry
   (unreleased, so its *Added* entry, no *Moves*).

**Acceptance.** On the Mac, `pytest -m oracle_grid tests/test_convergence.py -k glm` reads the table above. The
three consistency rows and `start_inf` should match to four digits or better, since the replica is the wheel to
1e-13 there; the decayed rows to about three. A consistency value that differs in its second digit means the
build is not this specification: find the difference, do not raise. Then `log_link_guard`'s Poisson case near
0.83 / 0.42 and `glum_twenty`'s Poisson cases at about half or less of today's.

**Not in this fix, and why.** Gamma and Tweedie under the log link carry the same term (`glum_twenty` gamma 0.15
and 0.10, tweedie 0.29 and 0.18 standard errors are likely it), but their `v` needs the dispersion, which the
model does not keep once the level is identified. A running Pearson estimate in the coefficient path is a new
failure mode (one target 1000 times its mean multiplies it by thousands for the rest of an undecayed stream) and
none of their ledger cases is failing. So the Poisson and a Tweedie at a power just above 1 differ by this term
for now; say so in the docs. Worth a PLAN entry after the release: a bounded dispersion for `v`, checked on the
adversarial streams first.

---

## 2. `second_opinion_glm_canonical.canonical_links` nulls

### Decision: (c). The count does not measure what it says; replace it. No model change, no raise.

### What the extra nulls are (wheel against base wheel, `e11_compare.out`)

The grid counts null predictions *after the first finite prediction*. That was "after the refit" while the refit
was the first thing to produce a fit. Since M8-3 a check that does not commit installs its fit, so predictions
start at row 64 on every seed of `outlier_at_row_30` (32 or 64 on the rare-category case), where base started at
row 64, 128, 256 or 512.

`outlier_at_row_30`, 20 seeds of 3,000 rows:

- The null rows after base's first predicted row are **identical on every seed**.
- All 19 extra counted nulls (10 seeds; 54 counted on the branch, 35 on base) lie in the stretch base withheld
  entirely. Seed 6, the one that moves the
  95th from 5 to 7: rows 82, 87, 107, 109, 111, where base predicted nothing before row 256.
- Rows with no prediction, all seeds: **5,091 on base, 1,334 on the branch.** The branch predicts 3,757 more rows
  and the measure reads it as two nulls worse.

`rare_category_near_0`: 4,352 unpredicted rows on base, 1,249 on the branch. Its one counted null (seed 16, row
674) is new: base predicted that row. The fit's `η` there is −0.0012; statsmodels' fit of the 674 rows before it
gives +0.040, a mean of 25 where the truth is 11 and the target was 6.3. That is the one-pass fit's known distance
from the batch fit in a direction 2% of rows inform (the case's gap is 0.2 standard errors at the median), landing
on the wrong side of a knife edge, once in 60,000 rows.

### Why not (b), a step that keeps `η` in the domain

The exact step already does that for the row it learns (`u > 0`). A prediction is made before the row is learned,
at an `x` the fit has not seen, and the domain `{b : x̃'b > 0}` depends on that `x`. Of the 54 null rows on
`outlier_at_row_30` (`e10_nulls_vs_batch.out`):

- on **31**, statsmodels' own in-domain fit of the rows before gives no mean there either, usually the same `η` to
  three digits (−0.0130 against −0.0130, −0.0289 against −0.0289);
- on **20** more, its mean is above every earlier target but the outlier (116 to 2,850, where targets run to 12);
- on **3**, it gives a usable mean (4.3, 9.9, 10.1) and the online fit does not.

So on 51 of 54 the null is the batch fit's own answer or better than it. Holding `η` above 0 at rows not yet seen
would constrain the fit beyond the likelihood and bias `eta_to_the_edge`, whose truth runs to `η = 0.05`. Any
finite number in place of the null would be invented. Withholding with `outside_link_range` is the right output.

### Fix specification

`tests/test_second_opinion_glm_canonical.py`:

- `online()` returns the coefficients, `unpredicted = int(np.isnan(pred).sum())` over the whole stream, and the
  count after the first prediction as today.
- The grid records `f"{name}_unpredicted"` (`exact=True`) in place of `f"{name}_nulls"`. The essentials keep
  asserting that the count after the first prediction is 0 on their three seeds, an absolute claim that needs no
  comparison across builds.
- The docstrings say why: a count from the first prediction rewards a build for starting later.

`oracles.toml`: the sixteen `..._nulls` cases are retired, each with a `[[retired]]` entry, as this branch retired
`robust_se_hc0_hc3_oracle`; the sixteen `..._unpredicted` cases get tables for CI's run to fill (`tolerance =
0.0`). Reason, for the entries:

> The case counted null predictions after the first finite one, which was "after the refit" while the refit made
> the first fit. Since an adaptive check installs its fit (review 584, M8-3) predictions start at row 64 where
> they started at row 64 to 512, and the count read the rows newly predicted as nulls: on outlier_at_row_30 the
> null rows after the old first prediction are the same on every seed of 20, the rows with no prediction fell from
> 5,091 to 1,334, and the count's 95th rose from 5 to 7. The grid now counts every row of the stream with no
> prediction, as the case of the same name ending _unpredicted.

Expected on the Mac (*wheel*): `outlier_at_row_30_unpredicted` worst 77, 95th 71 (base would read 512 and 512);
`rare_category_near_0_unpredicted` worst 65, 95th 64 (base 256 and 256). A later change that delays the first
prediction, or adds a null after it, raises the count either way, which is what the case should do.

---

## 3. Found on the way, outside the question

### 3a. Three more values pass the Mac's 5% and will fail CI's 2%

The ledger is CI's Linux; a Mac rerun is held to `tolerance_elsewhere = 0.05`. On this group the base wheel reads
the ledger to four digits, so these are real moves, not platform spread:

| case | branch (Mac) | ledger | over |
|---|---|---|---|
| `convergence.glm.consistency_at_32000` | 0.000429849 / 0.000265844 | 0.000417268 / 0.000253538 | +3.0% / +4.9% |
| `canonical_links.rare_category_near_0` worst | 0.5384 (seed 13) | 0.513677 | +4.8% |
| `canonical_links.log_linear_truth` 95th | 0.2496 (seed 4) | 0.243035 | +2.7% |

The first is item 1's bias and item 1 fixes it. The other two are Gamma inverse-link cases that item 1 does not
touch. I did not bisect them; the candidates are M8-1's penalty (`R` times the mean square is `R/3` for a feature
uniform on [−1, 1] and `R/50` for the 2% category, where it was `R`) and M8-3's installed fits. The same group's
other values hold or tighten (`covariate_order` worst 0.743 → 0.450, `tweedie_3` 0.963 / 0.914 of ledger,
`twenty_features` 0.961 / 0.960). My ruling if CI reads them past 2%: bisect as the consistency case was, and if
the commit is one of those two, **(a) raise** these two values with that reason. They are one seed's move of 0.025
and 0.007 standard errors bought by a penalty that no longer depends on the features' units, and unlike item 1
there is no error left behind to remove. Deciding it now saves a round after the push.

### 3b. BUG, older than B1: under the inverse link one far target collapses the fit for good

Same on the base wheel (`e14_outlier_fit_*.out`, `e13_pinned.out`). Gamma, inverse link, the grid's own streams:

- `outlier_at_row_1500`: on **5 of 20 seeds** the coefficients end near 0 (seed 8: 0.0008, −0.0003, −0.0005;
  truth 0.5, 0.15, −0.1; statsmodels 0.319, 0.058, −0.129) and the median prediction over the last 1,000 rows is
  51, 58, 68, 105 and 891 times the median target. `outlier_at_row_30`: 1 of 20 (seed 10: 2,400 times).
- Mechanism, read off seed 10's path: the outlier's exact step takes `η` at its `x` to about `1/y`, which takes
  the whole fit to near 0. Every row after it is scored at a tiny `η` and enters `G` at `W = 1/u²`: 1e7 to 3e15 on
  the rows printed, where the weight at the truth is 4 to 12. The fit is then frozen at the domain's edge. This is
  the log link's "starved for good" case, with a weight that has no bound as `η` falls to 0.
- Why the grid passes it: the gap is in statsmodels' standard errors, whose Pearson scale the outlier itself
  inflates (about 26 times: one squared residual of 1e6 over 3,000 rows against a dispersion of 0.5). A total
  collapse reads as 2.6 to 6.2, under the bound of 9.5, and the predictions are not null, so the null count misses
  it as well. Seed 10's 13 nulls on `outlier_at_row_30` are this fit crossing 0 at one corner.

Not caused by this branch and not fixed by either ruling. It needs its own task: a measure in the predictions'
units for the far-target cases (the median prediction over the target, as above) so the grid sees it, then a
remedy studied on those streams. The log link has two (the exact step's bracket, the cap of 1); the inverse link
has no unit-free cap today. A bound on the move of `ln η` in one row is the obvious candidate and is untested.

### 3c. Text that the measurements contradict

- "a bias of order 1/n" (module docs, the registration's `limit`, the `CONSISTENCY` comment): `k ln(n/n₀)/(2 μ̄
  n)` until item 1 lands.
- `online()`'s docstring in the canonical test: "every row up to the one that fills the refit's buffer is null"
  has not been true since checks install their fits.

---

## Evidence index (`.claude/coord/584/glm-ruling-evidence/`)

| file | what |
|---|---|
| `e1_actual_gap.py/.out`, `e1_actual_gap_base.out` | consistency on the branch wheel and the base wheel, both intercept signs, signed gaps by coefficient |
| `replica.py`, `e2_calibrate.out` | the replica against the wheel, seed by seed |
| `e3_variants.out` | as built, the old intercept ridge put back, the term in two forms |
| `replica2.py`, `e15_final_form.out` | the term exactly as specified (variance, bound, `ρ`) on the consistency cases |
| `e5_other_cases.out` | the group's other five cases: wheel, replica, the term with and without `ρ` |
| `e4_wide.out` | the twenty-coefficient Poisson grid; fitted against observed totals |
| `e6_binomial.py/.out` | binomial: calibration and the term |
| `e7_truth.out` | 2,000 seeds: bias against the truth, against the batch fit, root mean square error |
| `e8_no_refit.py/.out` | `log_link_guard`'s Poisson case through the test's own longhand |
| `e9_nulls*.out`, `e11_compare.out`, `e11_whole_stream.out` | the null rows on both wheels, seed by seed |
| `e10_nulls_vs_batch.out` | statsmodels' fit of the rows before each null row, at that row |
| `e12_canonical_grid*.out`, `e16_rare_seed.py` | the whole canonical grid on both wheels against the ledger |
| `e13_pinned.out`, `e14_outlier_fit_*.out` | the collapsed fits after a far target |

Not done: no Rust was built, so the term's cost is an estimate and its ledger numbers are the replica's. The two
Gamma moves in 3a were not bisected. The Gamma and Tweedie form of the term was not simulated.
