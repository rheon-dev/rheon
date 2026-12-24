**From the coordinator.** The second reader's findings on 395fa2199..06e812689. The fault behind the first three is filed as PLAN 1019 and given to another
session: do not fix it. On this branch, in one commit: take the six entries it names off `scripts/mutants_tolerated.toml` (they are killed with
1019's fix; list them in the commit message as "held by 1019"), correct the block comment beside them, and do the optional items. Then go on with AS.

---

# Review a2: 395fa2199..06e812689 (crates, scripts)

Production code: only `mod collapse_edge_tests;` (ddsketch.rs) and `mod sweep_af_finish_tests;` (ewridge/prior.rs), both under cfg(test).

Probes in `a2/` (checks.py, warm*.py), run on slot 1's wheel (qp.rs and bounded.rs identical to 06e812689; prior.rs differs by the mod line). Nothing built.

## Kind 3 / wrong list entries

- **must** scripts/mutants_tolerated.toml, `EwRidge::solve_bounded`, both entries (guard → `false`, `==` → `!=`): the reason is false. That guard is the `ridge_scale = "sum"` path (ewridge/bounded.rs), which calls `solve_qp` directly, so the singular-start rule of `solve_ridge_qp` (start from zero) never applies. Input: features a == b, y = 2a for 200 rows then 0.1a for 200, ridge=0, ridge_scale="sum", half_life=20, coef_max=[0.1, 10]. Model coef (0.1, 0.00284); `rheon.gram.solve` on the model's own Gram, and the same spec under ridge_scale="mean", give (0.0514, 0.0514). A cold start (the mutant) is the right one here. Same with an intercept. Change: remove the entries; give this path the singular rule, or drop its warm start; test model == gram.solve on duplicate columns.
- **must** (the fault behind it) crates/rheon-core/src/ewridge/bounded.rs (ridge_scale branch) and ewridge/prior.rs `solve_bounded_with_prior`: the bounded fit depends on history where minimizers tie or nearly tie, against the M10-6 rule in qp.rs. Also at ridge=1e-12 under the mean scale: model (0.1, 0.00284), gram.solve (0.05142, 0.05142). That is the solver's stationarity tolerance, so the singular rule alone does not cure it.
- **must** toml, `solve_bounded_with_prior` (both) and `init_slopes` `>=` → `<` (the `prev` one): with prior_from, prior_weight=1e-12, ridge=0, the same duplicate columns, the child reads (0.1, 0.00284) under mean and sum; a start from the prior (the mutants) is symmetric and reaches (0.0514, 0.0514), as prior_weight=1e-6 does. The `bp` `>=` → `<` entry has the same mechanism but I showed no input. Change: with the fix above, re-judge all six, and the block comment's "on a singular one the start is not used".

## Other

- optional scripts/mutants_equivalent.toml, mackay ratio `||` → `&&`: "lambda held and alpha no larger" does not hold in general (lambda_2 > 0, or gamma > 0 moves lambda to 1e12). It needs ratio = inf, which takes extreme magnitudes; no ordinary input. Reword.
- optional ewridge/sweep_af_prior_tests.rs:105 (`a_binding_bound_is_met_in_the_features_units`): `v.is_nan() ||` now lets target 0 be NaN, weaker than before. Require finite where a fit is expected.
- optional sweep_af_prior_tests.rs `a_prior_past_a_bound_pins_the_slopes_to_it`: NaN rows are skipped and the `sum` cases have no final finite check.
- optional evidence/sweep_af_fixed_point_tests.rs `a_direction_with_no_cross_moment_converges`: coef[0]'s expectation is built from the returned lambda and alpha; pin 1.125 (Python port 1.12499999999997) to 1e-9.

Names/comments not stating behaviour: 2.

## Checked

Recomputed in Python (over 25): the ddsketch edges (p, g, both sums, both pair masses, `<` at and one ulp past, both tails); the heavy-row Kish size and sum; finish tests' intercept 2 and counts 4/5; MacKay gram-zero (lambda, coef, gamma, alpha=1), gram-zero with lambda_2, infinite variance → None, no-cross-moment coef, the scaling case (144 passes, rel. error 3e-14 against 1e-7). The six equivalent entries other than the reword above hold on reading. Platform: the new exact equalities are IEEE arithmetic only (no libm); no fragile item. The removed variance test is covered (condition_tests.rs holds a good fit not ill-conditioned). The bounded-tests gap change (0.2 → 3.0) is a fix: x0 lies in [2, 4), so the old cut removed every row of target 1.

Not read: the rest of docs/TESTING.md beyond the oracle, platform and last-bits sections; unchanged test files except the helpers used. No mutant was run.
