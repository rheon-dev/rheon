# Review of batch CX (5bd94546a..b51b1e6a4): glm rows and steps, warmup sizes

By git only; nothing built. Read in full: guard_line_tests.rs, step_line_tests.rs, row_read_tests.rs, warmup/size_tests.rs,
tests/glm_curvature_reread.rs, the 12 equivalent and 3 tolerated entries, and the code each concerns.
Production code: `#[cfg(test)] mod` lines only. No test pins a wrong behaviour.

Must:
1. glm/guard_line_tests.rs, `the_guards_safeguards_reach_the_root_in_their_passes`: each `most` (10, 6, 22, 12, 22) is exactly the
   count the code takes. `guard_root` calls the platform's `exp`, `exp_m1` and `ln`, and the count moves with their last bit. In a
   Python copy, with 5% of results an ulp off, the bounds fail for 12%, 0.1%, 5%, 2% and 0% of the misroundings tried (20% off: 37%,
   4%, 16%, 10%, 0%). macOS arm64's math library gives the bounds' own counts, so it should pass there; Windows is not known.
   Change: bounds of 14, 10, 23, 13 and 30. At 5% off they fail for 0.8%, 0, 0.1%, 0 and 0. In the copy, 10 of the 13 safeguard
   mutants tried still exceed one of them (15; 11; 24, 33, 64; 14, 17, 26; 36). The other three are not caught by the present bounds
   either: `next >= lo`, `mid <= hi`, and the midpoint's `hi + lo`, which moves the root and so fails the root's check.
2. The same file, `the_guards_passes_are_counted_to_their_cap`: `assert_eq!(passes, PROX_PASSES)` holds only where the passes do not
   settle first; 3% of misroundings at 5% off settle sooner (56 to 63 passes). Change to `assert!(passes <= PROX_PASSES)`: a cap
   compared with `<=` gives 65 where the cap is reached, and no platform can fail it.

Entries (12 equivalent, all judged true; 3 tolerated):
- `h.is_finite() && h >= 0`: `read_of` gives only a finite `s² >= 0`. `prox_learn` 19 and 31: ratios 0, inf, NaN are refused.
  `learn_scales`: f = 0 changes nothing. `variance_power`: every reader checked (guard, cadence, curvature, level, deletion); an offset
  beside the negative binomial has no level, and the influence is off under its log link. `row_variance`, `-h_lo < hi`, `emit_se`: true.
  `guard_root` `>=`: no difference on 202,990 random inputs with `h = 0`. The two warmup entries: `has_terms` writes both fields.
- Optional 3: `scaled_weight` (two entries): true of rows, but `GlmRefit::fits` lets a saved state load with any `decay` in (0, 1], so
  one of 1e-300 reaches the line. Say so in the reason, or test it with `decay` set by hand.
- Optional 4: tolerated `prox_learn` `&&` to `||`: the reason is wrong for a Tweedie of `var_power = 4` under the identity link. The
  exponent is 2, so a ratio below 0 gives a `gamma` above 0 ((-3)^2 = 9), and all three columns differ with one of `q0`, `q1` below 0,
  column 25 included. It still takes a quadratic form below 0 by rounding. Correct the text; it gives no measured size either.
- Tolerated `learn` `capped`: the proximal root is at most the Fisher step for p <= 2 (the slope of G is at least W on the bracket);
  true. Tolerated `guard_root` `<=`: at most 1.4e-15 relative over the same 202,990 inputs; true, add the number.
Each `line_has` is found once in glm.rs, and the columns are the operators the reasons name.

Optional:
5. guard_line_tests.rs, last case: the pull underflows and the root returned is 0; assert `d == 0`, which is known, not only the count.
   Its comment has the penalty the wrong way round: it is far above the target's pull.
6. warmup/size_tests.rs: `full` is the code's own form through the code's own counter; write the byte count as a number.
7. guard_line_tests.rs: `bisect` shares `guard_root`'s formula, so at p = 1.05 both are 2.5 tolerances (4e-13) off the exact root and
   agree. Right for a test of the search; say so.

Recomputed, over 25: the guard's eight roots at 60 digits, df = 8, the steps 4/4 and 4.5/4, sigma = 4 and G = 5, the held rows n = 20 and
the pooled means of both extreme re-reads, 1e-200, 2.667 and 1/3 for the deletion, Kish 3, frozen rows 3, 2^-1000, the ln 2 and
1 - mu/y edges, the Tweedie counts, the 1e-12 load edge. TESTING.md's counts (2374; 858 in 820) are right.
Not checked: the running-mean tests' 1e-6 and the 1e-12 of the weight factor were not run.

Remove from the root before merging: BRIEF.md, caught-cx.txt, strip_tests.py, survivors-cx.txt.
Names and comments that do not state the behaviour: 1 (optional 5).
