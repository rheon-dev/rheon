# Review q, batch DO (kalman/nonlinear.rs), bac8322ac..9d20268ad

BASE: `git merge-base 9d20268ad wave-2026-12-23-4` is 0537382eb, and that diff also holds batch CJ (holt/ets.rs, read in REVIEW-q-cj.md).
DO alone is bac8322ac..9d20268ad (its brief is 6df7ae30c). No cargo run. A numba port of `RowPosterior::{at,slope,mode,bracketed}` with each
mutant is in q-do/port.py (searches: adv.py, adv2.py, ver.py, ver2.py, ver3.py). It uses the platform's `exp`/`pow`, not the libm crate, and
leaves out the start from an index with no mean.

## A fault in the crate (confirmed; left alone by the batch, not pinned by any test)
- kalman/nonlinear.rs:1490-1497 | must (crate, not this batch) | `grad * grad` overflows once |grad| > 1.34e154; `decrement` is infinite while
  `step` is finite, and the row counts as settled where it stands. The commit's row: delta 0, not flat; with `||` 30, flat.
  - It is wider than the commit says, and a stream can reach it with legal inputs. Weights and targets up to 1e100 inclusive are read, and what
    overflows is about w·y/φ (at an index of 0). At φ = 1, η = 0, v = 1 the port fails from w = 1e55 at y = 1e100, 1e75 at 1e80, 1e95 at 1e60
    (whole powers of ten tried), alike for poisson, gaussian (log), gamma and tweedie 1.5 and 2.5. The scale 1e-10 is not needed.
  - The row then teaches a wrong thing: the index stays at the prior and, not being flat, the row shrinks P as if it had placed it (in the port's
    formula to about 0), where the right answer is the clip with P kept. From `iterated_step` as read; the whole model was not run.
  - Only absurd data gets there: ordinary weights with y <= 1e100 do not in the families above. 
  - Fix to try: test `step.is_finite()` alone, or form the decrement as `grad * (grad / fisher)`. The `||` mutant changed 0 of 1e6 ordinary rows.
    Then a test on the commit's row and on (poisson, y 1e100, w 1e55, φ 1) kills 1492:40.

## Must
- scripts/mutants_tolerated/rheon-core-kalman.toml, `mode`, `t_cand` `-` to `+` (col 36) | the reason counts only the index. The mutant can also
  turn `flat` from true to false at the clip, and then P is updated where it should be kept. Gamma, log, η 8, v 1685.003592547624,
  y 11976459654182.332, w 1, φ 9.20086869961476: both end at 30 to 7e-15, but the variance is 1685 against 9.15. The slope at 30 is -6.3e-5
  (exact, 50 digits), so flat is right and the mutant wrong. Another: gaussian, log, η 29, v 211, y 85495836538594.92, φ 1.6827769903998648e29
  (211 against 184.6). 478 of 2e7 rows aimed at the clip, 1 of 6e6 random ones. Not `below-error`: try these rows in a test that asserts
  `flat`; if they do not part it under the libm crate, say in the reason that the flag can turn.
- same file, `bracketed`, `let mut width`, three entries (cols 45, 59, 59) | "at most 1.1e-11 of 1 + |index| apart" is false as a bound, and so is
  "sets only where the bisection starts": where the slope touches 0 within its rounding, another first width steps over that point or stops at it.
  Through `mode`: tweedie 3.5, log, η 26.198030218096534, v 126.16637868681863, y 19871812582.94488, w 1, φ 3.659314188336838e-15 gives
  δ -2.140 against -0.783 (`/`); η 12.860387970137062, v 6.206992154349445, y 25486.029712092106, φ 9.183128588742797e-08 gives -0.748 against
  -2.474 (`-`); up to 4.6 apart. 353 such in 7.1e6 rows aimed at a double root, none in 1.2e7 others. In the five looked at closely the
  exact slope there is within 1e-15 of its terms, so tolerating them is right. Reword: "or, where the slope touches 0 within its
  rounding, another point where it does".

## Optional
- mode_do_tests.rs, `a_row_whose_steps_converge_is_not_bracketed` | the index found is thrown away (`_`), only "no bracket" is asserted. Add the
  slope's sign change for the four log-link rows (port: holds at ±1e-6).
- mode_do_tests.rs, `a_row_with_two_minima_ends_at_the_one_first_downhill` | "however far the other lies" is not true of the code: the doubling
  width can step over a touch of 0 (above). Say "on these rows".
- mode_do_tests.rs, `within_the_time` | a 20 s wall-clock limit; the searches take microseconds, so it is safe, and it costs 10 ms a call.
- The tolerated `<`/`<=` at the clip (cols 25, 52): "the same point" is right, but the entry should say that `edge` is then set one step later.

## Checked
- Production: only `#[cfg(test)] mod mode_do_tests;`.
- Equivalent, both `* down` to `/ down`: true. `signum` gives 1, -1 or NaN (never 0), so the quotient is the product to the bit.
- Tolerated ties: `>` to `>=`, `<` to `<=` (two) parted no row of 1.2e7, half of them on whole-number indices and power-of-two scales; the
  midpoint's `<` to `<=` parted some, none past 1e-9.
- Columns: each points at the operator named, on a line found once in the file. docs/TESTING.md's 2427, 858 and 896 are the files' counts.
- Recomputed: all 18 rows put through `mode` and both direct brackets. Every bracket count, `flat`, sign change and clip end asserted there holds in the port
  on macOS arm64's `exp`, so the rows do not hang on the libm crate's last bits. The oracle `Case::slope` is the score written out, not a call
  to the code. The two-minima grid's smallest slope is 5e-5 of its terms, far above rounding.
- Exact equality (`ukf == ekf`) compares one path with itself.
- Not recomputed: the unscented step's own value (27 to 29). Not rerun: the kill list (130 caught).
- Names and comments that do not state the behaviour: 0.
