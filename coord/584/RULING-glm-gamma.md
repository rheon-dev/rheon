# RULING: glm's exact step under the inverse and power links (584, B1e)

Decided 2026-12-02 for the user ("take the answer without me"), after `RULING-glm-ledger.md`. Read-only: no build,
no cargo, no edit of a tracked file. Code read at fix-584-B1 4179d40ac (slot 3); the fix under review is fbc5dd27a.

**What the numbers are.** Three kinds, marked where they appear:

- *wheel, after*: slot 3's built module (08:34, newer than `glm.rs` at fbc5dd27a; the two later commits touch tests).
  *wheel, before*: integration-584's module of 08:05 (its `glm.rs` at 562e578c5: B1d's arithmetic with the
  quadratic pull; its other differences from fbc5dd27a's parent touch only null-target rows and an underflow).
  It reads the ledger on this group (0.538 / 6.22 / 0.293 where the ledger has 0.538 / 6.216 / 0.297).
- *replica*: `glm-ruling2-evidence/replica.py`, a numpy copy of the Gamma inverse-link path (the adaptive checks,
  `learn_scales`, `prox_learn` in both forms). Held to both wheels on 9 cases x 20 seeds x every row
  (`e3_calibrate.out`): coefficients to 3e-10 or better, predictions to 2e-8, no row null in one only; on
  `first_y_huge` 1e-4 (a fit at the domain's edge amplifies rounding). A replica number for arithmetic that is
  not built is a prediction. **The replica is the Gamma's only: nothing below was run for the Tweedie's proposed
  changes.**
- *derived*: algebra, said so.

## Summary

| item | decision | in one line |
|---|---|---|
| 1. Is the pooled-mean step right? | **Yes, with one condition it lacks** | Exact for a one-parameter family; at a far target it lands where statsmodels' fit lands when the row joins; and it removes the quadratic step's intercept bias (−0.10 SE at 3 coefficients, −0.28 at 21, to −0.01 and −0.002), which nobody asked of it. But it is applied where the fit has no mean to pool with: that is item 2. |
| 2. `rare_category_near_0` 0.846 | **Fix, no raise.** The test-local 1.2 goes back | Not one seed's noise: over 200 seeds the tail is heavier (max 4.58 against the quadratic's 1.40). Cause found and reproduced; a one-line gate removes it: the deviance form only where the row's share of the pooled weight, `w/(w + n)`, is at most `ADAPTIVE_H_CUT`. |
| 3. Far target among the committed rows | **Fix now, at the commit; it is not the cure and the ruling says what is left** | No commit while dropping one row would move any row's ln-mean by more than 1/4. Nothing a row; `first_y_huge` drift 14.4 → 0.21, `outlier_at_row_30` 12.1 → 0.055. With items 2 and 3 together no ledger value of the group rises. The cause underneath (the recursion's curvature goes stale) stays, measured, for its own task. |

With both fixes the replica reads every Gamma case of the grid under its ledger value or, for two that sat on it
before any of this, within 0.5% of it (table in section 4).

---

## 1. Is "n rows at the fit's mean under the family's deviance" right?

### Decision: yes. It is the right replacement, and better than its commit message claims.

### The algebra (derived, and the code checked against it)

Along the step, `b = β + t A x̃`, the pull `(b − β)'(G + P)(b − β)/2` is `(u − η)²/(2q)`, and it splits exactly:
`x̃'AGAx̃ = q − Σ P_i a_i²`, so the rows hold a share `ρ = (q − Σ P a²)/q` and the penalty `1 − ρ`. The code's
`pen_part`, `rows_share`, `n = ρ η (p−1)²/(q μ₀) = ρ/(q W(η))`, the pooled target and the `prox_root` call with
`q (w + n)/((1 − ρ)(p − 1))` are that algebra's stationary condition term for term. `u` lies between `η` and
`g(ȳ)`, `ȳ` between `μ₀` and `y`: still no overshoot, still `u > 0`, still monotone in `y`.

Why it is the right form and not one of several: under a canonical link the batch fit is linear in the targets in
*mean* space (`Σ x̃ (y − μ) = 0`). `n` rows at mean `μ₀` plus one row at `y` have their maximum at the pooled
mean, whatever `y` is. The quadratic is that statement's second-order expansion in `η`, and under these links
`η → 0` is a mean of infinity at a finite quadratic cost: that is the collapse.

### Verified

**(a) One parameter: exact at the row** (*wheel*, `e14_one_parameter.out`; a Gamma stream whose one feature is 0,
so the batch fit's mean is the running mean; 20 seeds, row 1,500's target times 1,000).

| | the far row's step: mean after / before | running mean's |
|---|---|---|
| after | 1.707 (median; 1.09 to 2.9) | 1.721 |
| before | 3.366 (median; 1.09 to **1,350**) | 1.721 |

**(b) Three coefficients: the far row lands where statsmodels' fit lands when the row joins** (*replica* for the
step, statsmodels for the fit of rows 0..1,499 and 0..1,500; `e7_far_step.out`). Mean at the row's features, after
over before, `outlier_at_row_1500`:

| seed | target / mean | n | pooled | quadratic | statsmodels |
|---|---|---|---|---|---|
| 2 | 920 | 467 | 2.96 | 452 | 2.84 |
| 4 | 1,276 | 923 | 2.38 | 354 | 2.26 |
| 9 | 806 | 1,462 | 1.55 | 2.2 | 1.56 |
| 18 | 277 | 799 | 1.35 | 1.5 | 1.35 |
| 0 | 788 | 104 | 8.5 | 682 | 14.0 |
| 13 | 3,128 | 235 | 14.3 | 2,882 | 4.7 |

Within 15% of statsmodels on 14 of 20 seeds and within a factor of 3.1 on all; the quadratic is 30 to 600 times
past statsmodels on 14. The six misses (the largest: seeds 0, 13, 19) are where the rows the pull stands for are
not at the row's features; sections 2 and 3 come back to that.

**(c) The collapse is gone, on 200 seeds, not 20** (*replica*, `e9_gate_many.out`): prediction drift past 0.5 on
43 of 200 with the quadratic (to 8.4), on **0 of 200** pooled (worst 0.261).

**(d) It removes a bias the quadratic step had on every stream** (*wheel*, `e4_signed.out`; the intercept's mean
signed gap to statsmodels over 20 seeds, in standard errors, the seeds' spread 0.03 to 0.09):

| case | before | after |
|---|---|---|
| `base` (3 coefficients) | −0.097 | −0.009 |
| `twenty_features` (21) | −0.278 | −0.002 |
| `heavy_noise` | −0.154 | +0.016 |
| `tweedie_1_5_zeros` | −0.096 | −0.013 |
| `tweedie_3` | −0.130 | −0.005 |
| `half_life_300` | −0.044 | **+0.050** |

This is the inverse and power links' counterpart of the second-order term the last ruling gave the Poisson: the
gap that grows with the coefficient count is gone. `twenty_features` worst 0.358 → 0.115, `base` p95 0.246 →
0.197 (*wheel*, `e2_table.out`). Under decay the sign flips and the size stays; section 3 explains it and is where
it would be removed.

### What it does elsewhere

- **Log and logit links, and every Fisher-step row**: untouched (the change is inside `prox_learn`). The last
  ruling's second-order term is untouched.
- **No refit, a refit given up or failed**: `rows_share = 0`, and the call is the old `prox_root(η, w q/(p−1), y,
  1/(p−1))` character for character, so bit-identical. The `fitted` flag is derived from persisted refit fields,
  so a loaded state continues the same way. No new state.
- **The Tweedie under the power link** takes the same form (the link is canonical up to a constant). *Wheel*:
  `tweedie_1_5_zeros` 0.294 / 0.222 → 0.193 / 0.159, `tweedie_3` 0.377 / 0.258 → 0.268 / 0.260.
- **The `fitted` gate is right, for a reason worth writing down.** `n = ρ/(q W(η))` turns curvature into rows at
  today's curvature. That is a count only where `G`'s rows were weighted near today's fit, which a batch fit
  guarantees and a cold start does not.
- **`_unpredicted`**: 64 where it was 64 or 65; `outlier_at_row_1500` 75 → 67; but `first_y_huge` 79 → **84** and
  `outlier_at_row_30` 77 → **85**. Those two, and their drift going from 10.7 to 14.4 and from 7.4 to 12.1, are
  the same defect as item 2, and item 2's gate returns them to 79 / 77 and 10.7 / 7.46 (*replica*).

### Two small things in the code

- `n` not finite (a `q` that underflows, or `q μ₀` that overflows) makes `pooled` NaN, `prox_root` returns `None`
  and the row teaches nothing, uncounted. Item 2's gate, written `weight <= H * (weight + n)`, sends a NaN to the
  quadratic; add `n.is_finite()` to it so an infinite `n` goes there too (the quadratic then returns `None` for
  `c = 0`, as before the fix, which is the honest "no move").
- The module docs' "It agrees with the quadratic to second order in the move, so a steady stream's rows are the
  same to that order" is true of one row and hides (d): summed over a stream the third-order term is the −0.10 to
  −0.28 standard errors above. Say so; it is the change's best number.

---

## 2. `rare_category_near_0` worst 0.846 against 0.538

### Decision: a fix. No raise. The test-local bound goes back to the file's rule from the build's measurement.

### It is not one seed's noise

200 seeds of the case (*replica*; the grid's are the first 20; `e5_rare_many.out`):

| | median | p95 | p99 | max | worst of each block of 20 |
|---|---|---|---|---|---|
| quadratic | 0.150 | 0.490 | 0.687 | 1.399 | 0.54 1.40 0.40 0.64 0.43 0.55 0.48 0.60 0.83 0.69 |
| pooled, as built | 0.178 | 0.517 | 0.875 | **4.579** | 0.85 **4.58** 0.46 0.67 0.43 0.87 0.40 0.88 0.69 0.61 |

Two things. The ledger's 0.538 is the first block's draw of a quantity that runs 0.40 to 1.40 across blocks, so a
single seed's move is weak evidence either way. And the pooled step's worst is the larger in 6 of 10 blocks (the
smaller in 3), with one stream at 4.58. A raise to 0.846 would record a defect as a property.

### The cause (reproduced; `e16_details.out` (b), `e6_rare_trace.py 31 rare_category_near_0 v`)

Seed 31, row 347: the eleventh row of the 2% category, at `x1 = −0.90`, target 3.19. The truth's mean there is
16.6, its `η` 0.060. The fit before the row has `η = 0.0006` at those features: a small miss in `η` (the fit's
standard error there is about 0.02) and a mean of about 1,500.

| | mean at the row's features, before → after |
|---|---|
| statsmodels, rows 0..346 → 0..347 | 1,091 → **31.7** |
| quadratic step | 1,651 → **45.6** |
| pooled step, as built | 1,518 → **4.6** |

`n = 0.001` there. The pooled form reads "the past stands for a thousandth of a row at a mean of 1,500", so the
row replaces the past, and the category's slope moves from −0.361 to −0.275 in one row (statsmodels' final:
−0.329, standard error 0.0135). It then stays: at the category's next three rows `n` reads 38, 113 and 76 with
11 to 13 rows in the category (the same rows, counted at the smaller curvature of the fit after the jump), so
later rows cannot bring it back. End: 4.58 standard errors, where the quadratic ends at 1.40.

Why the form fails there (*derived*, then measured). Along the step each past row `i` moves by `t_i = x̃_i'Ax̃/q`
of the row's own move. The rows' deviance along the step has the pooled form's third-order term times

```
κ = Σ_i w W_i t_i³ (η/η_i) / Σ_i w W_i t_i²
```

`κ = 1` when every past row sits at this row's features (one parameter; a category's own rows), `κ = 0` for a
quadratic. Measured from the rows at statsmodels' fit: **0.42 to 1.09** at the 20 far-target rows of (b) above,
where `n` is 104 to 1,462; **0.023** at seed 31's row, where `n` is 0.001. There the fit's `η` is an
extrapolation from rows whose own `η` is 100 times larger, the information about it is Gaussian in `η`, and the
quadratic is the right summary. `n` small is exactly "the fit does not know this row's mean": for the Gamma the
relative variance of the fit's `η` at the row is `ρ²/n`.

Seed 16 (the grid's 0.846) is the same thing in small: its refit commits at row 128 with no row of the category
in it, and rows 674 and 1,024 are taken at `n = 0.066` and `0.085`.

### Fix specification

`crates/rheon-core/src/glm.rs`, `prox_learn`, where `rows_share` picks the form (about line 1643):

```
deviance form  ⇔  fitted  &&  mean.is_some()  &&  rows_share > 0
                  &&  n.is_finite()  &&  weight <= ADAPTIVE_H_CUT * (weight + n)
otherwise the quadratic's call, exactly as where `fitted` is false
```

- `w/(w + n)` is the row's share of the pooled weight: its leverage in the pooled mean. The line is the library's
  leverage ceiling, the one the commit rule holds every row to (`h_max ≤ 1/16`), read at the row being learned: 
  the row moves its own mean at most 1/16 of the way to its target. `n ≥ 15 w`.
- It is not a count of the stream's rows and no row count is involved: a stream a million rows long has `n < 1`
  at a corner it has not seen. It is free of the target's units at every power (`q W` is) and of the weights'
  scale (`n` and `w` scale together). The other candidate, the variance of the fit's `ln μ` at the row at unit
  dispersion, is the same number for the Gamma and is not free of the target's units off it; do not use it.
- A row under the line takes the step it took before fbc5dd27a, to the bit. So the change claims the deviance
  form only where the library already calls a fit determined, and is the status quo elsewhere.
- No state, no layout change. Cost: one multiply and one comparison on a number the step has already formed; not
  measurable (and a row under the line skips the pooled arithmetic).
- `cfg(test)`: beside `quadratic_pull`, a switch that turns the gate off, so the tests below can fail.

**Where the line sits was scanned, not assumed** (*replica*, 200 seeds, `e20_gate_line.out`; `n ≥ c w`):

| c | p95 | p99 | max | the rare slope: mean signed, rms |
|---|---|---|---|---|
| 0 (as built) | 0.517 | 0.875 | 4.579 | +0.134, 0.408 |
| 1/4 | 0.448 | 0.693 | 1.318 | +0.078, 0.239 |
| 1 | 0.429 | 0.693 | 1.318 | +0.057, 0.229 |
| 4 | 0.390 | 0.619 | 1.380 | −0.011, 0.207 |
| 16 | 0.485 | 0.676 | 1.405 | −0.133, 0.240 |

Any line from 1/4 to 16 removes the failure (seed 31 reads the quadratic's 1.3 to 1.4), so the result does not
hang on the constant. 4 reads best on this one case because the two forms' biases on a category's first rows
have opposite signs and cancel near it. That is a fit to one case, not a reason, so the ruling takes the
library's line. If someone later wants 4 they need a derivation, not this table.

**Expected** (*replica*, the grid's 20 seeds; `e21_acceptance.out`): `rare_category_near_0` worst **0.520**, p95
0.432 (ledger 0.538 / 0.452). 99.3% to 99.8% of exact-step rows stay on the deviance form, and every other Gamma
case moves by under 0.01 except two:

- `outlier_at_row_1500` p95 2.22 → 1.73 (better).
- `eta_to_the_edge` worst 0.703 → **0.815**, against a ledger of 0.791: one seed (4), the largest of 200 under
  every form (0.795 quadratic, 0.703 pooled, 0.816 gated; over 200 seeds the p95 reads 0.180 / 0.184 / 0.187).
  **If item 3 lands with this, that value reads 0.412 and nothing rises.** If the gate lands alone, this is a
  3% raise with that reason.

**The test-local bound.** 0.75 → 1.2 followed the file's own rule (half as much again as measured) mechanically,
and that rule assumes the measured worst is the arithmetic's. It was a defect's. Set it by the same rule from the
build with the fix: 0.65 if item 3 lands too (worst 0.432), 0.78 → keep 0.75 if not.

**Tests.**

1. Rust, both sides of the line (the user's rule for every threshold): a state after a batch fit and a row at
   features where `w/(w + n)` is just under 1/16, whose step equals the deviance form's (gate off) to the bit and
   differs from the quadratic's; one just over, whose step equals `quadratic_pull`'s to the bit. `n` infinite and
   NaN each take the quadratic's call.
2. Rust, the failure itself: a fit with a category of about ten rows, and a row of that category at the `x1`
   where the fit's `η` is within a tenth of its own standard error of 0 (solve for it from the fit), its target
   ordinary. With the gate the row's mean lands within a factor of 2 of a batch refit's with the row
   (`batch_with_se`); with the gate off it lands more than 5 times past it. Docstring: seed 31's three numbers.
3. `tests/test_second_opinion_glm_canonical.py`: an essentials cell `("rare_category_near_0", 16)`, the stream
   whose category starts after the commit, held at half as much again as measured (replica: 0.432 with the gate
   and 0.846 without, so it fails on today's build).
4. Module docs: the gate with its reason (the three numbers of row 347, `κ`), in place of nothing.

---

## 3. A far target among the rows the refit commits

### Decision: fix it now, at the commit, by an influence condition. It is a bound, not the cure; what it leaves is measured and named.

### What is actually wrong (derived, then measured to the digit)

Not that the committed fit is the far target's: that fit is the maximum of the likelihood of those rows, and
statsmodels' is the same. What is wrong is the handover. The batch fit re-weights every row at every pass; the
recursion that follows freezes each row's curvature at the fit that scored it. A fit one row owns is a fit that
will move a long way as rows dilute that row (as `1/N`), and under these links curvature goes as `μ^p`: the
committed rows sit in `G` at a curvature that is too large by the square of however far the mean has since
fallen, so they count for more rows the further the fit moves from them. For the Gamma, one parameter, `n₀` rows
committed at mean `μ_c`: the mean then falls about as `N^(−1/2)` where the batch fit's falls as `N^(−1)`, a drift
of

```
½ ln(N/n₀)          growing without bound, slowly
```

*Replica*, `first_y_huge`, the seeds that commit at 256 rows (`e10_first_y_huge.out`): +0.22, +0.60, +1.02, +1.27
at rows 500, 1,000, 2,000, 3,000, against 0.33, 0.68, 1.03, 1.23 from the formula. Commit at 512: 0.86 against
0.88. The grid's median of 1.63 is this (its seeds commit at 64 to 512 rows). The worst seeds (a drift of 5 to
14) are the same thing with the far row at leverage 1.00 in a 64- or 128-row commit: the plane pivots about it
and the far side of the design goes to the domain's edge.

Under decay it is worse, not better, which I expected the other way and checked (`e22_decay.out`): the batch fit
forgets the far row at the half-life's rate, the recursion at half that rate, so the drift grows *linearly*,
about `t ln 2/(2 · half-life)`, until the row is gone. `first_y_huge` under a half-life of 300: median 3.85, worst
15.3 at row 3,000 (*replica*, the gated step).

### The condition

The commit is safe when no single row owns the fit, and "owns" has a precise meaning here: taking the row out
moves some row's mean far enough to change its curvature. The check already has what that needs.

`run_refit`, the adaptive branch, links not defined at zero (the inverse and power links; the scope of the exact
step). In the leverage loop that is already there, keep the row `i` with the largest

```
D_i = (v_i score_i)² quad_i / (1 − h_i)²         = r_i² h_i/(1 − h_i)²,  r_i its Pearson residual
```

(`v_i wk.score`, `quad`, `h` as the loop forms them; `D_i` is the squared length, in the information norm, of the
fit's move when row `i` is dropped). After the loop, the one-step fit without that row is `b − d`,

```
d = (G + P)⁻¹ x̃_i · v_i score_i / (1 − h_i)             one solve from the factor in hand
owned  ⇔  h_i ≥ 1,   or   max_j |x̃_j'd| > ¼ (p − 1) η_j      one pass over the buffer's rows, row i included
commit = (primary || bulk_settled || decay_plateau) && !owned
```

- `|x̃_j'd|/((p − 1) η_j)` is the move of row `j`'s `ln μ` (`η = μ^(1−p)`; `p − 1 = 1` for the Gamma). 1/4 is
  `√ADAPTIVE_H_CUT`, the library's line for a determined `ln μ`, the same number the log link's `precise` uses.
  Write it from the constant.
- The one-step deletion is Pregibon's (1981, *Logistic regression diagnostics*); `D_i` is Cook's distance without
  its dispersion. No dispersion enters, deliberately: the question is how far the fit moves, not how many
  standard errors that is. A studentized version (`e11_veto.out`, `e13_veto_many.out`) gives the same answer on
  the far-target cases and holds back ordinary commits at large `N` for moves of 2% in the mean; this one does
  not (below).
- No row count anywhere. The candidate is the top row only: every other row's move is bounded by
  `√(q_j D_max)`, and scanning all pairs is `n²`.
- The installed fit (`commit || 2 edf_alone ≥ edf`) is unchanged: a check that does not commit still installs.
  The cap's commit (`at_cap`) is unchanged: it commits whatever the rows say. A fixed `refit_rows` or a
  `refit_span` has no checks and is unchanged.
- The plateau's commit is held back too. I first reasoned it should go through (the curvature fades with the
  rows); the linear drift above says otherwise, and under decay the far row's ownership ends by itself, so the
  wait is bounded by a few half-lives. `e22` could not separate the two on the grid's stream (no plateau fires
  before row 4,096 at a half-life of 300), so this is *derived*; the fixer's Rust test should hold it at a short
  half-life.
- Log and logit links: `owned = false`, bit-identical. They do not need it: for the Poisson the same recursion
  follows `1/N` exactly (`W ∝ μ`), for the Gamma's log link `W` is constant.
- No state, no layout change, no schema.

**Cost.** Nothing a row: `prox_learn` and `step_into` are not touched. A check gains about 6 flops a row in its
existing loop, one solve (`k²`) and one pass of `n (k + 2)` flops, beside a refit of 10 to 100 passes at
`n k²/2` each and the leverage pass at `n k²/2`: under 2% of a check at 3 coefficients, less at more. Not
measured (no build). **The real cost is memory and refits on the streams it holds**: a stream with an owning row,
or a category still in its first rows, keeps its buffer and re-fits at each doubling, to the cap at worst (256 KB
a group by default, already reserved). *Replica*, 200 seeds: `base` commits where it did on all 200;
`heavy_noise` has 31 commits at 512 rows where it had 3; `eta_to_the_edge` 8 at 1,024 where it had none;
`rare_category_near_0` 115 at 512 rows or later where it had none, 20 of them at 2,048 and 4 not within the
stream. That last is the condition working (a category of three rows is owned by them), and it is why that case
tightens. Check whether any `budgets.toml`
memory case runs a glm under these links through a commit; none that I know of.

### What it does (replica, the grid's 20 seeds; `e17_veto_lnmean.out`, `e21_acceptance.out`)

| case | gap worst / p95, as built | with items 2 and 3 | drift median / worst, as built | with items 2 and 3 |
|---|---|---|---|---|
| `first_y_huge` | 1.187 / 1.164 | **0.477 / 0.141** | 1.63 / 14.4 | **0.208 / 0.211** |
| `outlier_at_row_30` | 5.009 / 2.848 | **0.175 / 0.174** | 0.12 / 12.1 | **0.016 / 0.055** |
| `rare_category_near_0` | 0.846 / 0.426 | **0.432 / 0.295** | 0.002 / 0.008 | same |
| `eta_to_the_edge` | 0.703 / 0.264 | 0.412 / 0.273 | 0.002 / 0.011 | same |
| `outlier_at_row_1500` | 5.365 / 2.217 | 5.296 / 1.725 | 0.035 / 0.261 | same |

Over 200 seeds `rare_category_near_0` reads median 0.073, p95 0.425, p99 0.626, max 0.839, against 0.178 / 0.517 /
0.875 / 4.579 as built. The gate is still needed with the condition in: seed 16's category arrives after its
commit, where no condition at the commit can see it (`e19_gate_with_condition.out`: ungated, the first 20 seeds'
worst stays 0.846).

### What it does not do, and the test must not hide

`first_y_huge`'s drift of 0.21 is `½ ln(3000/2048)`: the stream never commits in 3,000 rows, each doubling
installs the batch fit again, and the 0.21 is the recursion's drift since the check at 2,048. The condition moves
the handover to where the far row no longer owns the fit, or to the cap, and after the cap the same drift starts
from there:

- *Replica*, 30,000 rows, cap 8,192 (`e12_long.out`, `e17`): drift 0.25 to 0.61 on 7 of 8 seeds
  (`½ ln(30000/8192) = 0.65`) and 3.29 on one; without the condition 2.4 to 14.4.
- Cap at 512 rows, 3,000 rows (`e16` (c)): median 0.92, worst 5.26.
- Half-life 300 (`e22`): median 0.71, worst 1.07, where it was 3.85 and 15.3.

So add one recorded case that runs past its cap: `first_y_huge` with the group's `max_state_bytes` holding 512
rows, its `_prediction_drift` in the ledger (replica: 0.92 / 5.26) and no bound beyond finite. The change that
cures the recursion then shows as a tightening, and nobody reads 0.21 as "fixed".

### The cure, and why it waits

The pooled step has a companion it does not take. If the pull stands for `n` rows at the fit's mean, then after
the step those rows are at the new mean and their curvature is `n W(u)`, not `n W(η)`:

```
G ← G + (W(u)/W(η) − 1) (G a)(G a)'/(a'G a) + w W(u) x̃x̃'        a = (G + P)⁻¹x̃;  G a = x̃ − P∘a;  a'G a = q − Σ P a²
```

`k²/2` more flops a row and no new solve. With one parameter this makes the recursion the running mean: after a
far target the fit as built ends 0.10 under the batch fit in the log on average and 0.29 at worst (it forgets
the far row about `(μ after/μ before)²` times too fast), and with the re-read 0.0000 and 0.0001 (*replica*,
`e15_one_parameter_reread.out`; *wheel* for the 0.10, `e14`). It is also where the bias under decay goes
(`half_life_300` intercept +0.050 → −0.001) and it lowers `base`'s p95 from 0.197 to 0.137, to 0.098 with the
gate (`e8_variants.out`).

It is not ready, and I tried the obvious variants so the next person need not:

- Symmetric, as written: `outlier_at_row_1500` worst drift 0.26 → 2.2 (3.0 with the gate) and
  `rare_category_near_0` worst 0.52 → 2.4. Where the pooled step overshoots (the `κ < 1` seeds of 1(b)), today's stale curvature forgives it and the
  re-read locks it in.
- One-sided (curvature only ever read down, as the row's own `min(W(η), W(u))` is): every case's median gap rises
  to about 0.5; it under-counts the past on half the rows (`e8b_variants.out`).
- Min-move (whichever form moves less): keeps the far-target fix, gives back a third of 1(d)'s bias.

What it needs is `κ`, which is a third moment of the rows and not in `G`. That is a study: a PLAN entry after the
release, "the exact step's curvature after the step (inverse and power links)", with this section as its start.
Until then the honest sentence for the docs is: under these links a fit that moves far after its refit commits
(a far target that dilutes, a level that drifts without decay) lags the batch fit by about half the log of how
far the batch fit has moved.

### Tests for the condition

1. Rust, both sides: a buffer whose top row's move is just under 1/4 commits at the check and one just over does
   not (`refit[j].done`), found by scaling one target. `d` against `crate::oracle`'s LU of `(G + P)` on a hand
   case, and against an actual refit without the row to the one-step's accuracy. `h_i = 1` is owned. Under the
   log link the same buffer commits as today, to the bit. A short half-life with a far first target: no plateau
   commit while owned, and a commit once it is not.
2. `tests/test_second_opinion_glm_canonical.py`: drop `FAR_AT_THE_REFIT`; every case holds `PRED_DRIFT`. The
   `GRID` bounds of the cases that move, by the file's rule from the build. The past-the-cap case above.
3. Text: the module docs' "The rows the refit's commit fits are another matter ..." is replaced by the condition,
   the `½ ln(N/n₀)` it leaves and where; `_spec_glm.py`'s refit paragraph gains the condition in a clause; the
   CHANGELOG's glm entry.

---

## 4. Acceptance for B1f (items 2 and 3 together)

*Replica*, a prediction until built (`e21_acceptance.out`). The Gamma cases; "of ledger" in brackets.

| case | gap worst | p95 | drift worst | unpredicted worst |
|---|---|---|---|---|
| `base` | 0.206 (0.69) | 0.198 (0.77) | 0.011 | 64 |
| `covariate_order` | 0.459 (0.62) | 0.232 (0.65) | 0.028 | 64 |
| `eta_to_the_edge` | 0.412 (0.52) | 0.273 (1.00) | 0.011 | 64 |
| `first_y_huge` | 0.477 (0.40) | 0.141 (0.12) | 0.211 | 76 |
| `first_y_tiny` | 0.199 (0.67) | 0.196 (0.78) | 0.011 | 64 |
| `half_life_300` | 0.074 (0.67) | 0.074 (0.84) | 0.049 | 64 |
| `heavy_noise` | 0.364 (1.005) | 0.137 (0.47) | 0.017 | 64 |
| `log_linear_truth` | 0.250 (0.94) | 0.177 (0.71) | 0.010 | 64 |
| `outlier_at_row_1500` | 5.296 (0.85) | 1.725 (0.28) | 0.261 | 67 |
| `outlier_at_row_30` | 0.175 (0.035) | 0.174 (0.061) | 0.055 | 77 |
| `rare_category_near_0` | 0.432 (0.80) | 0.295 (0.65) | 0.008 | 65 |
| `target_in_other_units` | 0.207 (0.71) | 0.199 (0.81) | 0.011 | 64 |
| `weights_with_zeros` | 0.146 (0.57) | 0.131 (0.56) | 0.014 | 55 |

- The replica is the wheel to 3e-10 on these cases in the two forms that exist, so a value that differs in its
  second digit means the build is not this specification: find the difference, do not raise. (`first_y_huge`
  alone may differ in its third.)
- `heavy_noise` worst and `eta_to_the_edge` p95 sit on the ledger (1.005 and 1.003, inside CI's 2%); both are as
  they were before any of this.
- `twenty_features` (10,000 rows, not replicated): the wheel reads 0.115 / 0.101 and neither change should move
  it past rounding. `tweedie_1_5_zeros` and `tweedie_3`: **not replicated**. The wheel reads 0.193 / 0.159 and
  0.268 / 0.260 against ledgers of 0.298 / 0.228 and 0.392 / 0.282, so there is room; `tweedie_3`'s heavy tail
  will hold some commits back. If either rises past its ledger, bring it back rather than raise it.
- Then `uv run python scripts/oracles.py rerun second_opinion_glm_canonical.canonical_links`: it should ask to
  tighten throughout. State fixtures and goldens that carry an inverse- or power-link glm past a commit will move
  in their values (no layout change).
- The exact step's cost stays B1e's measurement (108 → 132-135 ns a row, arm64, load 7); the gate adds nothing
  to measure. That number still needs its `[[raised]]` budget entry and CHANGELOG *Performance* line from CI.

---

## Evidence index (`.claude/coord/584/glm-ruling2-evidence/`)

| file | what |
|---|---|
| `e1_gather.py`, `e1_batch.py`, `e1_*.pkl` | every case x 20 seeds on both wheels; statsmodels' fits. (The "before" package was integration's 08:05 module beside `git archive 562e578c5 python/rheon`; removed after the run, 164 MB.) |
| `e2_table.out` | before against after, every case and every seed that moved |
| `replica.py`, `e3_calibrate.out` | the replica, held to both wheels |
| `e4_signed.out` | signed gaps by coefficient: the bias, 1(d) |
| `e5_rare_many.out`, `e6_rare_trace.py` | `rare_category_near_0` over 200 seeds; a seed's rare rows one by one |
| `e7_far_step.out` | the far row's step against statsmodels' fit with and without the row; `κ` |
| `e8_variants.out`, `e8b_variants.out`, `e8c_gate_in_rows.out` | the candidates on the grid: gate, min-move, the re-read, the one-sided re-read (`e8b_variants.py` as it stands is the script that wrote `e8c`) |
| `e9_gate_many.out`, `e20_gate_line.out`, `e19_gate_with_condition.out` | the gate over 200 seeds; where its line sits; whether it is still needed with the condition |
| `e10_first_y_huge.out` | the checks and the path after the commit, seed by seed: the `½ ln(N/n₀)` |
| `e11_veto.out`, `e13_veto_many.out` | the studentized condition (not chosen) |
| `e17_veto_lnmean.out`, `e12_long.out`, `e22_decay.out`, `e16_details.out` | the condition as specified: grid, 200 seeds, 30,000 rows, under decay, past a cap of 512; seed 31's row |
| `e14_one_parameter.out`, `e15_one_parameter_reread.out` | one parameter, on the wheels and with the re-read |
| `e18_seed31.out`, `e21_acceptance.out` | the notable seeds under each form; the acceptance table |

**Not done.** Nothing was built, so every number for the gate and the condition is the replica's. The replica is
the Gamma's: the Tweedie's two cases under the proposed changes are unmeasured. `twenty_features` was not run in
the replica. The condition's cost a check is an estimate. The plateau's hold-back is derived, not measured. The
re-read was tried in three forms on the grid and not studied further.
