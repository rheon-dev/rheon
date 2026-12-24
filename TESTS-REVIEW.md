# Second reading of batch AH (593ebd084..628a72203)

From a reader who had no part in the work. Settle every 'must' line except those under 'Joining with wave', which the coordinator does at the merge; the optional ones where cheap. Delete this file when done.
**The coordinator's note:** the faults of section 3 are filed: `leaf_interval` as PLAN 1034, `first_mix` and `mix` as PLAN 1035, `PooledClipPlan` as PLAN 1036. Do not change the crate, let no test hold their wrong answers, take eq:5407, eq:5441 and the entries eq:4978 to 5013 off the list and name their mutants in the commit message as held by 1035 and 1034.

All paths are under crates/rheon-core/src/ unless given in full. `htc` is hoeffding_tree_classifier. Lines are those of 628a72203. `eq:N` is scripts/mutants_equivalent.toml line N, `tol:N` scripts/mutants_tolerated.toml line N.

## 1. Changes outside tests (none moves behaviour in a non-test build)
- htc.rs:841 `switches::pool();`, :932 `log_pdf_at` is now `switches::log_pdf_at`, :1245 :1511 :1597 :1932 `switches::slow_read();`, :2915-2957 new `mod switches`. Outside cfg(test) it re-exports the same `log_pdf_at` and holds empty `#[inline(always)]` functions. optional
- htc/split.rs:163 `super::switches::cold_clip();`: the same, empty outside tests. optional
- solve.rs:1065 `#[cfg(test)] VECTORS.with(..)`, :1152 VECTORS in the cfg(test) thread_local. optional
- htc.rs:2915 the doc comment about `log_pdf_at` for a hurdle factor stands on `mod switches`; move it to the function. optional
- dist_fit.rs: `mod mutant_tests;` only moved. Every other src line is a `mod` under cfg(test).
- Repo root: caught-ah.txt and survivors-ah.txt are in the tree at this sha. Delete before the merge. must

## 2. Expected value from the code under test
- htc/mutant_tests.rs `naive_bayes_by_definition` takes the code's `hurdle_term`; `best_cut_by_definition` its `split_merit` and `cut_bounds`; `hurdle_by_definition` its `TwoPartPool`. Each piece has a test of its own elsewhere, so say in the comment that only the wiring is held here. optional (3)

## 3. Wrong behaviour: faults in the crate
- normalized_conformal.rs:230-250 `min_window_for_coverage`, reached from user configuration at hoeffding_tree_regressor.rs:457 (`leaf_interval`). The first loop steps down one row at a time on rounding. A port gives 9,537 steps at coverage 1-1e-10, about 2.5e8 at 1-1e-12, and an estimated 1e10 at 1-1e-13 and 8e11 at 1-1e-14, so `leaf_interval=[0.99999999999999]` in effect hangs validation. The answer is also short: 99,999,998 at 1-1e-8 (exactly 99,999,999) and 999,999,968 at 1-1e-9 (exactly 1,000,000,028). Compute it exactly from the double's bits, without a loop. The new entries eq:4978-5013 pass over the stepping as harmless. must (file it)
- htc.rs:1927-1939 `first_mix` and :1946-1975 `mix` read "all zero so far" off observers whose values were clipped (:2402). A nonzero value can be clipped to exactly 0. Ported: rows 9.5, 7.5 (class 0), 7.5, 7.5 (class 1) have mean 8, sd 1, span 8, so -5 in class 2 is learned as 0. A true 0 in class 2 is then not seen as a mix, and a later nonzero 3 is. Needs an envelope that ends exactly at 0, so rare. must (file it)
- htc.rs:1941-1945 (`mix`) and htc/observer.rs:40-45 say the nonzero statistics are "what statistics kept from the leaf's first row would hold, to the bit". They are not once a row was clipped: before the first zero they are copied from clipped observers, after it they take raw values. Ported, one outlier of 1000 among 40 rows: class mean 5.18 copied, 54.8 from the rows. So the fit depends on whether the first zero comes before or after the outlier. Decide which is meant and correct the code or the two comments. must (file it)
- htc/split.rs:194-200, 300-301 `PooledClipPlan` is documented bit-identical to `clip_to_pooled_span`. It is not where the pooled sum of squares is subnormal (values near 1e-162): 27,929 of 400,000 such random cases differ. No practical size; correct the comment, or take the exact path when `s` is below the smallest normal. optional
- dist_fit/lattice/mutant_tests.rs:148-149 accepts a log mass up to 40 below the true one: `normal_interval_ll_score(1000, 1002)` is 35 nats low. The test says so honestly. The scores are right to 1e-4. Raise it as a limit of the 8-point rule. optional
- htc/mutant_tests.rs:2067 holds `cdf_w2(2.0) = 0` for a point mass at 1, where the true share is 1. It is river's convention; say so in the comment. optional

## 4. Fragile
- htc/mutant_tests.rs:2546 `assert_eq!` of the crate's `libm::log2(c)` against the platform's `c.log2()`, at c = 5 as well. Use `libm::log2`, or the literal 2.321928094887362 with a tolerance. must
- solve/mutant_tests.rs:141 the lanes test now runs on aarch64 with `pulp::aarch64::Neon`, the call production makes at solve.rs:1183. Two lanes there as in V2, so the vector count holds by reading; not run.
- No timing test and no slow one found by reading.

## 5. Weak
- krls/mutant_tests.rs `the_grown_bytes_are_those_held` holds a lower bound only. optional
- htc/mutant_tests.rs:173 pins `repeated_weights(8e307, 4)` at an infinite second value where :174 caps at MAX. No weight within the 1e100 bound reaches it; drop it or cap both. optional

## 6. Names and comments: 1
- htc/mutant_tests.rs:1623-1624 the comment says two features, the line sets `n_features = 1`, which it already is. As it stands the first damage is refused by the order or by the range. Set 2 features (and observers for them) or drop the line. optional

## Entries of the equivalent list that are false (5 of 104)
- eq:5292 `HurdlePool::term`, `*` to `/` in `obs[f * nc + c]`. `f / nc + c` is class `c` only while `f < nc`. At `f >= nc` it is another class's observer, whose `n` differs: two classes, mixed feature 2, class 0 reads class 1's weight. Remove it and add a test with a mixed feature at or past `nc` and unequal class weights. must
- eq:5407 `first_mix`, `&&` to `||`. After the clip above a class can hold min 0 and max 9.5; a nonzero row then mixes under the mutant and not in the code. Remove, with the fault above. must
- eq:5441 `mix`, `&&` to `||`. The same state: the mutant starts the statistics empty, the code from the observers. Remove, with the fault above. must
- eq:5737 and eq:5761 `PooledClipPlan::clip`, `<` to `<=` at column 28 (two and three classes). At equality with a subnormal bound the exact clamp does move `x`: n 20, s 1e-322, x 1.133e-161 is clamped to 1.103e-161 (two classes, ported; three by the same reasoning). Move to the tolerated list with that size, or take the exact path for a subnormal `s`. must

Held only because no real run writes the state; a hand-made file that the loader accepts tells them apart. Say so in the reason. optional
- eq:4873 `Fit2::learn` (its reason says so already); eq:5529 `restore` ratio (a schema 72 file that carries squared weights); eq:5094 and the htc `counts[cc] > 0.0` entry near eq:5319 (a class of count 0 whose observer has rows).

The other 99 hold: most by proof on reading. Tried by script: the second loop of `min_window_for_coverage` (4.5 million coverages, no counterexample).

## Tolerated list, 12 new
- tol:1276 `cdf` at eta 1e-5: the size is right (mpmath: 5.07772873e-314 true, 5.07772846e-314 the expansion). At z = -5 the expansion is right to 1e-16, so the 1e-13 there is the incomplete beta's error, not the expansion's. Correct the reason. optional
- tol:1297 `score_const_deriv` and `log_norm` at 1/32: right. mpmath gives 0.00778217063134796 and -0.92674976312464037, both the series' values.
- tol:1268 `cdf` at u = 1: the two forms are equal in exact arithmetic; the 4.4e-16 was not re-measured.
- tol:1620 `EwQuantile::next` and the `prev` entry: endless only while the zero bucket has no weight; with weight there the walk ends. Say so. optional
- The other loops (`settle` twice, rcov, window_moments twice) and tol:1675 hold on reading.

## Recomputed (mpmath, or exact by hand)
student_t cdf at -8, -2.5, 3 and ppf at 1e-15, 1e-30 (eta 9.9e-6); the far-out 0 and 1 (30 values); stirling tail at 20; the 0.95 quantile 5.13838078532145; lattice ll, gc, gs; gmm 3.1875; solve 1/0.19; krls 0.25/5.25 and 0.25/(1e14+0.25); F = 6 on 1 and 4; bounds 1.06, 0.866, 0.82, 1.30 and gain 0.918; Gini 0.125; Cornish-Fisher g1 to g4; log2 5; repeated weights; shares 3/7, 4/7; Bernoulli B12, B22. More than 25 values, in 6 files. No expected value was wrong.

## Joining with wave-2026-12-23-4 (7fa8ce680)
- htc.rs: besides the conflict at :1608 (keep both the wave's `NB_SCORED_DIVIDED` line and `switches::slow_read();`), git merges in `#[path = "hoeffding_tree_classifier/mutant_tests.rs"] mod mutant_tests;` twice (merged lines 2976 and 2980), which does not compile. must
- htc/mutant_tests.rs: two unrelated files (725 lines there, 2,680 here). Keep both, rename one, for example `survivors_tests.rs`, with its own `mod` line. Joined in one module `cfg`, `leaf_of`, `close` and `rows` would clash. Overlap by content, not needed twice: hurdle bytes, the share of 1 refused, damaged leaf states, a class without rows read at the prior. must
- dist_fit/lattice/mutant_tests.rs:79: the wave declares `read` a `Mutex` (:71), so take its `read.lock().unwrap().push(x)`; this side's `try_borrow_mut` does not compile there. must
- cluster/kmeans/mutant_tests.rs:249: take the alias `type Break`, drop the `allow`. optional
- dist_fit/student_t/mutant_tests.rs:17: ...305e-16 or ...304e-16, both within 1e-12; the true value is 6.2862967688283046e-16. optional
- ensemble/bagging/mutant_tests.rs:99: take both arrays. optional
- solve/mutant_tests.rs:216, :384: take the `Variant` alias and either loop. optional
- scripts/mutants_equivalent.toml is split into scripts/mutants_equivalent/ on the wave: move the new entries there. eq:4873 is already in rheon-core-dist_fit.toml, one `nb_scored` `<` entry may be in rheon-core-hoeffding_tree_classifier.toml (same line, other columns), and the first four new tolerated ones (student_t) are already in the wave's tolerated list: drop them. Every `line_has` is still found in the wave's sources. docs/TESTING.md's counts must be made again. must
- By reading, no test of this batch fails on the wave's code: the functions they call differ there only in test counters. Not run.
- New src test files are all called mutant_tests.rs, so the libm audit skips them.

## Not done
- Not read: the bodies of htc/drift.rs and tree_drift.rs, all of nb_prior.rs, the audit's skipping code in tests/libm_audit.rs, and rcf.rs, lincon.rs, gw_metrics.rs, krls.rs beyond the functions the entries name.
- Nothing was built or run; the faults above are shown by Python ports, not by the crate.
