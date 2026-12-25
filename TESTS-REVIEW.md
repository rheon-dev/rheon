**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: the fault of the library
is filed as PLAN 1073, leave that code alone. Inputs were derived by reading and ports: where the crate differs, trust the crate and say so.
Then run the closing checks if they are still to run, delete this file and any brief, list, `caught-*.txt` and `strip_tests.py` still on the branch,
and commit with "Done: AV review" in the message.

# Review y, batch AV: 0637ebc4b..b1f04a57f (dynamic_factor/em.rs, 665 mutants)

Nothing built. Read whole: em.rs, em/av_tests.rs, the list entries. T = crates/rheon-core/src/dynamic_factor/em/av_tests.rs.

## Must
- scripts/mutants_tolerated.toml, the three `Stats::step_decay` entries (4 mutants: 37 `+`->`-`, 55 `*`->`+`, 59 `*`->`+`, 55 `*`->`/`) |
  their size, "at most 1e-12 relative", is false. The step differs by up to a third where `f * f` underflows, at a step below 1e-162.
  Example, all legal: 4 held rows of weight 1e100 (V = 4e100, V2 = 4e200), a row of weight 1e-70, floor 3, `lam` = 1.875e-171 (567
  half-lives). As written `f * f * sq` is 0, the count reads 3.06, and `lam` is returned, at a true count of 2.685. Every one of the four
  mutants goes on to the root and returns 1.1986 `lam`, true count 3.000. With 3 rows and `lam` = 2.5e-171 the ratio is 1.333.
  There the mutants are right and the code wrong (next section). |
  Preferred: write the denominator `f * (f * sq) + w * w`, and add the test
  `step_decay(1.875e-171, 1e-70, 3.0)` at V = 4e100, V2 = 4e200: count (in the form `f * (f * sq)`) 3 to 1e-9. That fails today and passes
  after. Then re-word the entries for the new line and re-run the four mutants (the columns move). This is a library change, one line:
  the coordinator's to allow. Until then, state the exception in all three reasons:
  "but below a step of 1e-162, where `f * f` underflows and the code takes the step whole (up to a third apart)".
- Joining the wave | scripts/mutants_tolerated.toml is a directory there. Move the three entries to
  `scripts/mutants_tolerated/rheon-core-dynamic_factor.toml`, set docs/TESTING.md's counts from the joined files, and drop caught-av.txt
  (a working file at the root).

## Fault of the library (not in PLAN.md of wave-2026-12-23-4)
- em.rs, `Stats::step_decay`: `f * f * sq` underflows for a step under about 1e-162 beside large held weights, so Kish's count reads
  high, the floor is passed over and fewer rows are kept than the module docs promise (2.685 for 3 above). Needs weights some 160
  orders apart and a gap of 540 half-lives or more. Low. Cure: `f * (f * sq)`.

## Optional
- T, `variance_of` | the same branches as `Stats::variance` and `residual`, copied. The two hand-valued tests below it
  (`a_residual_is_held...`, `a_variance_is...`) do hold the values, so nothing is lost; say in its comment that they are the check.
- T, `a_committed_step...` | `held` calls `before.residual`, the code under test. Use `if intercept && sqi > lev * vi {rss} else {min}`.
- T, `a_series_of_factors_without_spread_keeps_its_fit`, last line | asserts only `!=` where the value is known:
  C / G = 2 / 5, so `close(&[w.next.lam[1]], &[c * 0.4], 1e-12, ..)`.
- T, `a_shift_is_the_sums_of_the_shifted_rows` | says "every sum", compares S and fbar. Also compare C, G, M, ybar, V_i with `want`.
- Kind 6: 1 (`(1) * k + 1`, stray brackets).

## Checked and fine
- Production: only `#[cfg(test)] mod av_tests;`.
- The equivalent entry (`rotate_packed`, `i + 1..r` -> `i * 1..r`) holds: the extra pass k = i writes only the diagonal, which later passes
  do not read and `diag` overwrites.
- Away from underflow the tolerated reason holds: the four counts are never above the real one, k <= floor puts the root at or
  below the step; 200,000 random draws (weights .1 to 3, floors 2 to 9) gave no difference at all.
- Values recomputed in Python (y-av/kish.py, y-av/steps.py) or by hand: the 7 Kish cases (5 at k, 2 at the floor, with steps of 0.999
  and halfway), the 4 residual and 6 variance values, 3 degrees of freedom, the pivot at exactly the floor (0.1564... - b^2 = 1e-10 of it,
  to the bit), the refused transitions (S_xx = 0, Q = 0, then Q = 1/4), the kept series (mu = 7 + 3 delta).
- The sums, the M-step, the commit and the rotations are held to sums over the rows and `crate::oracle`: independent of the code.
- Kind 4: exact equalities only on whole or plainly rounded arithmetic, no libm. No timing. Small sizes.
- The two timeouts counted as caught (383:43, 489:33) have failing tests by the commit messages; I did not see the logs.
