# Review n, batch CO: d9c6f7991..14e766dc7 (refs/vm/survivors-n), ordinal.rs

Nothing built or run. Read whole: the nine ordinal test files, both ordinal toml diffs, ordinal.rs, refit_rule.rs's code. `serving_tests`, `pairs_tests`,
`start_gate/mutant_tests` and the first 10 equivalents (6 ordinal/pairs, 4 start_gate) were read as batch BV (REVIEW-n-bv.md) and not again. Arithmetic: co_check.py here.

## Must
- scripts/mutants_equivalent/rheon-core-ordinal.toml, `Ordinal::try_start` `> with >=` (ordinal.rs:1680) | must | FALSE, a test can catch it. "`kept` is never at least `kept^0.65`" fails at
  `kept == 0`: `0 <= 0.075 && 0 >= pow(0, 0.65)`. Before the first try `decay_tried` grows by `1/decay` at each rescale (to `f64::MAX`), so `decay / decay_tried` underflows to 0 with
  the buffer not empty. 16 rows, `Halflife(1.0)`, clock steps of 80 (72 and 75 do it too, 100 does not): the decay arithmetic gives `kept == kept_mid == 0` at the first try, 14 rows
  held. The mutant then reads a plateau and commits at the first try if that fit converges; the original never does. Remove the entry; add that stream with `assert!(!m.start.done)`.
- scripts/mutants_equivalent/rheon-core-ordinal.toml, `levels_placed` `> with >=`, columns [24] (2394, `m0 > 0.5`) | must | Not equivalent, a rounding tie. `m0` is `all - w * scale`,
  a subtraction, so it can round to exactly 0.5 while the other class's own count is a few ulps above a half. At `cut = inf` (`max_se = inf`):
  `levels_placed(&[0.26397750696879857, 1306.967505080043], 690.1594156087951, inf)` is false, the mutant's true. Move it to tolerated, kind `rounding`.
- scripts/mutants_tolerated/rheon-core-ordinal.toml, `Ordinal::read` `> with >=` (1138) | must | FALSE reason, and it hides a stated rule. "Which no fit reaches": a balanced two-class
  logit stream with `x = 0` starts at `ln(8/8) = 0`, gradient 0, so `p = (0.5, 0.5)` to the bit. The module docs promise "the first on a tie" (ordinal.rs:23), and so does the public docstring (python/rheon/_spec_ordinal.py:174). Remove the entry; test it:
  two classes, params 0, installed, `max_se = inf`, `x = 0`, `pred[0] == 0.0`.
- scripts/mutants_tolerated/rheon-core-ordinal.toml, `levels_placed` `&& with ||` and `> with >=` [17, 29] (2406) | must | `rounding` is the right kind, the size is wrong. "Under 2^-53 of
  the weight (over 10^15 rows)" holds for an ordinary `max_se`. At `max_se = inf` a last class whose count is a few ulps above a half parts them at a weight of about 3,000:
  `[2719.6523101778926, 384.82869164843555, 0.42369360259143457]`, w2 2631.056512218518 (`||`); `[507.05512846962785, 2548.848931597846, 0.323892596128211]`, w2 1979.7792118955101
  (column 29). Column 17 never parts them (`below * scale` is at least the first class's count, above a half), so it is equivalent. Reword.
- docs/TESTING.md:1864, 1881 | must | the counts match the files now (2356; 860 in 821 entries); recount after the entries above move.

## Optional
- ordinal.rs:2399-2410 (production, not this batch's change) | optional | the threshold loop is redundant in exact arithmetic: the smaller side of a threshold holds a class no larger than it,
  and `1/(m - 1/2) + 1/(M - m - 1/2)` falls towards `M/2` (249,415 thresholds in exact rationals, no exception). Deleting it would retire 9 of the 12 tolerated mutants. The module docs'
  "for a middle class neither implies the other" is true of one class alone, but all the class checks together imply every threshold's; say so.
- ordinal/start_tests.rs:144 | optional | `passes == 4` is the code's own count with no source. Compare it with the cold start's fit on the same rows instead (fewer passes).
- ordinal/start_tests.rs:295 | optional | `ridge_age == 1.0` can notice nothing: the stream has no decay, so it is never anything else. Use a half-life or drop it.
- ordinal/levels_tests.rs:57 | optional | the comment says "one bit past it", the test uses 1e-12.
- BRIEF.md, caught-co.txt, survivors-co.txt at the repository root | optional | the session's own files; leave them out of the merge.

## The other new entries, each derived: true
- Equivalent: `default_ordinal_max_se` (the constant is 1.0); `dead` (equal, infinite or NaN thresholds each leave a class whose `ln p` is not finite, in all three branches of `Cats::eval`);
  `levels_placed` 2384, `&&` [22, 43] and `>` [16, 49] (total 0 or inf, w2 0: every count is 0, NaN, or has a rest of 0); `leverage` `&&` [15, 33] and `>` (each `h` is in [0, 1]; `s1` 0 or inf
  gives a NaN Kish size, which both rules refuse).
- Tolerated: `above -=`, and the last line's `- with +`, `- with /`, `+ with -` (each only loosens a check the class check implies); the warm start's tie; `H_CUT`'s tie.
- All 23 lines of survivors-co.txt have an entry.

## Checked and fine
- Production: only `#[cfg(test)] mod` declarations in ordinal.rs, pairs.rs and start_gate.rs. No behaviour can move.
- Recomputed, over 25: the frozen room 3 (14 numbers in rows of 5) and in restore_tests 3 of width 6; buffer weights 0.5, 1.5; the four `forgets` products; the caps' rows and bytes of the four
  configs (576, 1008, 2912, 11592); level counts 2.5/2.5, 0.5 and 3.5, 1.5/0.5/2, and 0.06386, 0.0421; ridge 24 and 6; top-ups 1, 0.75, 4, 3.75; the rescaled products 1e290 and the two past
  the doubles; the cold start's 0.27686 and -0.80679; the plateau's 0.1234; shared weights 2, 4, 2; the first try 16 and midway row 25.
- Platform: exact equalities are on dyadic numbers, stored copies or single divisions. `exp(ln 0.25)` (accessor_tests.rs:18) is 0.21 of a spacing from 0.25, so a libm within half an ulp or so gives 0.25.
- Not computed: the margins of the seeded streams' replay and level verdicts in start_tests.rs.
- Tests that pin a wrong behaviour: none. Comments that do not state the behaviour: 2 (levels_tests.rs:57, moment_tests.rs:190).
