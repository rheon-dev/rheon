**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: the fault of the library
is filed as PLAN 1074, leave that code alone. Inputs were derived by reading and ports: where the crate differs, trust the crate and say so.
Then run the closing checks if they are still to run, delete this file and any brief, list, `caught-*.txt` and `strip_tests.py` still on the branch,
and commit with "Done: AT review" in the message.

# Review e, batch AT: 8fbf5900e..8ce15c905 (the first half of qp.rs)

Nothing built. Read whole: qp.rs, qp_parts_tests.rs (P), qp_solve_tests.rs (S), the 27 + 4 list entries. `e-at/port.py` is a Python port of
`solve_qp` in the same doubles. It reproduces every iteration count S pins (9, 11, 4, 1, 4, 7, 2, 200, the one-step starts) and its answers.

## Must
- scripts/mutants_tolerated.toml, `solve_qp`, `eq_free && !direct_target` -> `||` | "the status never differed" is false, and "both answers pass
  the same stopping test" with it. 2.96 million random problems of my own (nearly singular H, c up to 1e8) gave one where the code answers
  `Failed` and the mutant serves the right point:
  h = [[12.724764546860193, -5.789704571048686, -3.145918936332368], [-5.789704571048686, 2.8426213315943123, 1.5200397839961688],
  [-3.145918936332368, 1.5200397839961688, 2.254317090389407]], c = [0.13800245740549694, 62645326.32503814, 5512.419892754261],
  lo = [-1, -1, 0], hi = [1, 2, 1], a = [0, 1, 1], rhs = 0, x0 = [-0.7016643071905968, -1, 1].
  Code: `Failed`, 8 iterations. Mutant: `MaxIter`, 9, x = [0.010845188026, 0, 0]; the optimum is [0.0108451875, 0, 0] (c1 drives x1 to its
  most, 0, then x0 = c0 / h00). A caller can act on that, so the kind `below-error` does not hold as written.
  The cause is a fault of the crate (next section). | Fix the fault first, then measure again and keep the entry with the new figures.
  If the fix waits, say in the reason: "one problem in 3 million parts in status: the code answers `Failed` where a sum of terms all 0 is left
  5e-324 off, and the mutant closes it", and name the PLAN task. Do not add a test that expects `Failed`.
- the same file, `solve_subproblem`, `aw > 0.0 && aw.is_finite()` -> `||` (kind "input-bound") | the reason does not carry. A Hessian near 4e-309
  does not make `aw` overflow: scaled, its diagonal is 1 and `aw` is 1 (port: 4e-309 I, a = (1, 1): `Converged`, aw = 1); unscaled, its pivot is
  under `cholesky_strict`'s floor of 1e-13 and the line is never reached, so the "three cases" that ended `Failed` tested the singular path. |
  The mutant itself may stay. Say: "the two part only at `aw` of 0, below 0 or `+inf`. `aw` is `a' (L L')^-1 a` of a
  factor whose pivots all pass 1e-13, so it is above 0, and it overflows only where some 25 coordinates each sit at that floor in a chain;
  `w` then overflows too and both answer `Failed`." Checked: 4,000 chains built with pivots at 1e-13 to 1e-9 gave no `aw` <= 0; a chain
  of 24 gave 5e280, one of 26 a NaN, which both refuse.
- The branch's last commit says "the final checks are still to run". | Run them (the 2 + 27 + 4 settled ones, the lints, `quick.sh --extended`)
  before the merge.
- Joining the wave | scripts/mutants_tolerated.toml is a directory there: move the 4 entries to `scripts/mutants_tolerated/rheon-core-qp.toml`, set
  docs/TESTING.md's counts from the joined files, drop caught-at.txt (a working file at the root).

## Faults of the library
- NEW, qp.rs `on_sum` / `sum_left` | the case above. The free pair of the sum ends at y = [.., 5e-324, 0] with rhs 0: what is left is 5e-324, and
  its rounding, 4 (d + 2) eps 5e-324, underflows to 0, so the point is "off the sum" and the solve answers `Failed` on a bounded, feasible
  problem. It fails from three other starts too ([0, 0, 0], [0, -.5, .5], [1, 0, 0]). PLAN 1045 has the title (`Failed` on a feasible, bounded problem of
  uneven scale) but not this cause: add it there or give it a number. Cure: a floor on the rounding, such as `f64::MIN_POSITIVE`.
  Rare: 0 of 230,000 well-conditioned problems at c from 1 to 1e8.
- The flat coordinate beside c0 = 3e6, the sum row of 1e5 beside 1e-3, and 1e9 beside 1e-9: all in PLAN 1045.

## Optional
- S, `a_start_the_solve_could_not_leave_is_never_served` | its case is PLAN 1045's first: `Failed` where [1, -1] is the answer. It accepts both,
  rightly, but does not say so, as the two others do. Name it in the comment.
- S, `a_solve_cut_off_is_judged_where_it_stopped` | `MaxIter` must take exactly 200 iterations, so a change that stops sooner with the same honest
  status fails. Drop that assertion, or say why the count matters.
- S, `a_converged_answer_is_on_its_sum` | asserts nothing today (the solve ends `Failed`). Fine as a guard; say so.
- S, `a_problem_of_many_bounds...` | the doc says 300 coordinates and about 600 iterations; the test has 120 and takes 241.
- S, `a_column_with_no_spread_meets_the_sum_the_others_cannot` | the 1.0 / 4.25 of the unstandardized case is never read. Put 1/3 in the table
  and use it for both.
- P, `a_reachable_sum...`, last case | "the end's size counts too, where the sum asked is small beside it" is not what it shows: |rhs| is 2e6 too, and the
  slack passes on it alone. No input can show it, since a sum within the slack of an end is of its size. Cut the comment.
- Lists | several new reasons end their lines in `\\` instead of `\`: TOML then keeps a backslash and a line break in the text. Use one.
- Kind 6: 3.

## Checked and fine
- Production: only the two `mod` lines; `holds_to_the_optimum` in a test file became `pub(super)`.
- The 27 equivalent entries, one by one: none false. Closest looked at: `!fresh && ..` -> `||` (the gradient depends on y alone, so more
  computing changes nothing); `met = !has_eq || ..` -> `&&` (`is_optimal` at the rounding implies it at GRAD_TOL while 4 (d + 2) eps is under 4e-11, d up to
  45,000); the four guards of `solve_ridge_qp` (`solve_qp` refuses the same with the same output); `aw > 0.0` -> `>=`; the columns 28 and 84.
- The two loops are endless: with nothing left, `0 <= 0.5 * 0` holds for ever while the rounding is negative (seen in the port).
- Expectations: hand-worked residuals (9), the pinned multiplier 2.25 and its 2.5, reachable sums (13), sum_left and its rounding (4), rooms (7),
  eigenvalue limits (12), ridge answers (0.2, 1/3, 2/3, 0.7) all recomputed; the rest go to `crate::oracle`, the enumerated optimum or a closed form.
- Kind 4: no libm; `sqrt` and plain arithmetic only, which do not differ between platforms, so the pinned counts hold on arm64 and Windows.
- `git merge-tree` with the wave: conflicts in docs/TESTING.md and the tolerated file only; no clash with the wave's `mutant_tests`.
- Not done: which mutant each test kills was not traced for all; the ridge wrapper was read, not ported.
