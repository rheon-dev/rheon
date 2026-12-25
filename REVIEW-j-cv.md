# Review j, batch CV: refs/hand/j^1..refs/hand/j (glm adaptive check, glm cadence)

By git only; nothing built, no mutant run. Read whole: both test files, `glm/adaptive.rs`, `glm/cadence.rs`, the 9 new entries. Read in part: `glm.rs`, `refit.rs`,
`refit_rule.rs`, `family.rs`, `cfg.rs`, `curvature.rs`, and the late-row path of rheon-polars `stream.rs`. Scripts: j-cv_check.py, j-cv_tie.py (here).

The tests have no must. All five musts are entries.

## Must
1. scripts/mutants_equivalent/rheon-core-glm.toml, `super::Glm::join`, `&&` to `||` | not equivalent. "A first penalty of 0, which a positive ridge never is" is false:
   `penalty_of` returns `ridge * mean_square`, which underflows to 0 at a mean square above 0, and a feature has no lower bound (`usable` bounds it above only).
   Input: no intercept, `solve_every` set, no refit, `standardize` unset, ridge 1e-10, `x = [1e-160]`, y = 2, weight 1. The mean square is 1e-320 and the penalty 0. `G` is 0 at the
   join, so there is no factor. The original returns false on every row, counts a solve failure each time and never learns; the mutant holds `pen[0]` at the ridge and joins, and
   its first solve gives eta = 1. A ridge of 1 does it too, at weights of 1e-100 and x = 1e-115 (the ridge is scaled by the mean weight).
   Change: a test on that input, or move it to tolerated with this difference stated.
2. same file, `Glm::adaptive_check`, `if w2_sum > 0.0` to `>=` | the reason is false, and the two can part. A row learned late is handed at `w_own * decay.factor(age)`
   (rheon-polars stream.rs, `let w = if late`), with no floor, and `refused_step` checks `usable`, not `usable_weight`. So a check can run on a row lighter than 1e-100, where
   another target's newer row has aged this target's whole buffer. With every weight near 1.5e-162, `w2_sum` is 0 and `w_sum^2` is not (64 rows: 9.2e-321): Kish's count is 0 in
   the original (no commit) and infinite in the mutant (may commit).
   Change: move it to tolerated, "past the input bound", naming that band (about 540 half-lives late at weight 1, 206 at weight 1e-100).
3. scripts/mutants_tolerated/rheon-core-glm.toml, `if d_i > d_max` to `>=` | no size stated, and the size is not small. Two different rows can tie to the bit and move the fit by
   different amounts. Built in j-cv_tie.py with the crate's order of operations: Gamma, inverse link, b = (1, 0, 0), ridge 1, 405 rows; rows (2, 0) and (0, 2), both y = 1.5, tie at
   D = 0.00564488. Without the first the fit moves 0.011, without the second 4.89, because a row at (0, 1000) of weight 1e-30 is read in the move. The line is 1/4, so the original
   does not see an owner and the mutant does: it withholds the commit. "An exact tie: one no input can be built to reach" (TESTING.md) does not hold either.
   Change: state it: which of two tied rows is watched is a convention; it can decide whether this check commits or a later one does.
4. same file, `moved > ADAPTIVE_H_CUT.sqrt()` to `>=` | no size stated. Change: add that at exactly 1/4 the original may commit at this check and the mutant waits for a later one.
5. same file, `cadence_row`, `moved.abs() > cap` to `>=` | true, but no size stated. At the tie the mutant takes `min(exact, 1)` where the original takes `exact`. The row's exact
   step is never longer than its Fisher step (the score falls at least as fast as the frozen weight says; powers 1, 1.5 and 2 and the negative binomial, 300 random rows each,
   agree), and above a power of 2 the exact step is taken only where it is the shorter. So they differ by the root's last bits at most. Change: say so.

## Optional
- cadence_row_tests.rs `a_cadences_row_is_its_definition`: the second-order arm runs at lam = 1 only, where rho is 1. An arm at lam 0.97 with the term would hold rho in the cadence.
- cadence_row_tests.rs `a_guarded_step_is_counted`: one row, so the count is 1; assert that, not `> 0`.

## The other 4 equivalent entries, each judged true
- `h > h_max`: `h` is at least +0 and never NaN (`min(1.0)`), so an equal value is written over itself.
- `adaptive_check`, guard `>` to `>=` (column 24 checked): `phi` is read by `precise` and the replay alone; infinite or NaN fails both.
- `replay_of`, guard to `true`, and `>` to `>=`: `phi` goes to `refit_rule::replay` alone, which returns infinity unless `phi > 0` and finite; Pearson's sum is never below 0.

## Recomputed (numpy, from the module docs; 18)
Half the cut: h = 1/32 and 1/8, Kish 23.27. Dispersion: deviance 11.507282898, df 39, Pearson 10. Replay: edf 1.892857, phi 0.773014, L 2.696339. Kish: 20.00004 against 32, largest
leverage 0.05. Bulk: 1 of 3. Cook: far row 0.01303 over centre 0.00500, move 0.0209854, commit allowed. Under edf: weight 1 against 2. Few rows: 5 against 30.5, move 0.538 if it were
read. Slide: edf 1/2, phi 2, L 1/2. Ridge 1e300: h = 0. Re-solve: 6/7. First period: 13.863 and 0.139. By hand: the clip at 40, both `2^1000` systems, 1.7e308 + 1e308, `c x^2` = 1e313.
The cadence longhand was replayed on its own data: the cap bites 40 and 94 times; the second-order variance is inside its bound on 168 rows, at it on 26.

## Checked and fine
- Production: two `#[cfg(test)] mod` blocks. No behaviour can move.
- No expectation comes from the code under test; the systems are solved by `crate::oracle`'s LU. No test pins a wrong behaviour.
- Platform: exact equality only on values with no library call, or `exp(0)`. Tolerances 1e-12 on short sums, 1e-9 on the 200-row run.
- Counts: 2507, and 935 in 897, agree with the files. No entry is listed twice in its file.
- Names and comments that do not state the behaviour: 0.
