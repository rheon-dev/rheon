# Brief: kalman's nonlinear observation, then the numeric faults of garch and glm

This file is the session's instructions; delete it in the branch's last commit. The branch now stands on the merged branch: fetch and
reset to it first. Your earlier work is merged. Push only to `vm/fix-904`, at least every 30 minutes, unfinished work marked `(wip)`.

**Model:** Opus at high effort: these are correctness faults in released models. Haiku may coordinate and never does the work.

**Read first:** `CLAUDE.md` (hard rules 2, 3, 5, 8, 9; no row counts as fixes; output moves settled by an oracle), and in
`docs/records/PLAN.md` tasks 1028, 1029, 1030, 1027, 973, 1016, 1024.

## In this order, each in commits of its own

1. **1028** (kalman, log and logit: an index past the clip stops the filter for good). Both `iterated_step` and `ukf_step`. Hold the index
   and the step to the range the clipped objective has. Settle what the row teaches there (its curvature is 0 on the flat side) from the
   objective itself, not by a rule of thumb: a row that says nothing must not shrink the variance as if it had. The right answer is the
   clipped objective's minimum, found apart (dense search or bisection in the test). Tests: Poisson, binomial, Gamma; `ekf` and `ukf`; one count of
   1e14 at row 500 in a stream of mean 5, and that later ordinary rows bring the prediction back, with how soon.
2. **1029** (under `standardize` a late target's level starts at 0): `level_open` in `size_slots_counting`. Test against the same stream
   without `standardize`, `ekf` and `ukf`, one and two targets, with leading nulls.
3. **1030** (the step's cap can end off the mode). A step that has not converged must say so or go on by a method that does.
4. **1027** (garch's projection stops at a point that is not the nearest): hold the stop to the KKT conditions, exact solve where it fails.
   Measure how often a real stream meets it, and the cost.
5. **973, 1016, 1024** (glm's proximal steps and Tweedie deviance at the ends of the doubles). Each case listed there becomes a test with
   its root found apart, by mpmath or bisection in exact arithmetic.

## For each

- The failing test first, seen to fail, then the change. A test on each side of every condition you add.
- 1027 to 1030 are in 2.2.0, so a saved 2.2.0 model continues under the changed step. The state's layout must not change. For each say in
  `EXCEPTION-<task>.md`, at the root, which saved models read otherwise (which settings, which releases), what moves and by how much on
  ordinary streams, and every case that gets worse; compare with 2.2.0 (`pip install rheon==2.2.0` in an environment of its own). The owner
  decides on it: do not number it, and do not edit CLAUDE.md or `STATE-CONTINUATION.md`.
- Ordinary streams must not move: report the largest difference in ulps on streams that never meet the fault, and the cost a row.
- A CHANGELOG entry each, reader-facing docs without task numbers, the PLAN entry moved to `PLAN-INDEX.md`.
- Other sessions write tests for mutants in `kalman/`, `garch/` and `glm/prox.rs`: put your tests in files of your own ending in `_tests.rs`.
- Leave frozen fixtures alone; name those that would have to be regenerated.
- Close with `scripts/quick.sh --extended`, fmt, clippy and ruff on the last commit. The last commit's message starts with "Done:" and says what
  was not run. Push after 1 to 3 with a message starting "Ready for review: 1028 to 1030", and go on: a reviewer reads those while you work.
- A question goes in a commit message after the word "Question:"; go on with the next item meanwhile.
