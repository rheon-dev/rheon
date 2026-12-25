**From the coordinator.** Correct the "must" points; the rest is optional. Tests and lists only: the fault of `hmm`'s counts is PLAN 1059, to be
fixed elsewhere, so leave the library code and the older test at `hmm.rs:5124` alone. Leave your test of that row out, and name in this
commit's message any mutant that only it caught. The "Merge" section is the coordinator's, but rename your `hmm/mutant_tests.rs` to
`hmm/definition_tests.rs`, with its `mod` line and its name in the libm audit. The mutant left in `check_psd_prior` waits for the fix of
PLAN 999: leave it. Inputs were partly derived by a port: where the crate differs, trust the crate and say so. Then delete this file and
commit with "Done: BD review" in the message.

# Review of batch BD, 9e58e08e9..8cf18df64 (refs/vm/survivors-d), against wave-2026-12-23-4

BD was handed over at 8565f0f62; REVIEW-d.md read up to 9e58e08e9, so nothing earlier is unread. The range also holds AL's answers
to REVIEW-d.md (d8e782c3f). `hmm` is `crates/rheon-core/src/hmm/mutant_tests.rs`, `sm` is `hmm/smooth/mutant_tests.rs`, `st` is
`hmm/stabilized/mutant_tests.rs`, `nl` is `kalman/nonlinear/mutant_tests.rs`, `eq` and `tol` are the two lists, all at 8cf18df64.
"Seen on a wheel" is slot 2's built extension (its checkout is at 26b5ecc9b), run read only from Python.

## 1. Production code

Three `#[cfg(test)] mod mutant_tests;` lines (hmm.rs, smooth.rs, stabilized.rs). Nothing else; no behaviour can move.

## 2. Values from the code under test

None. The expected values are definitions written out, or hand numbers.

## 3. Tests that pin wrong behaviour

- must, F1, a library fault: `hmm:431` `a_row_no_pair_of_states_explains_adds_no_transition` asserts `m.a == [0; 9]` for a row that
  a pair does explain. Means 0, 1, 1000, variances 1, `p = [.5, .5, 0]`, every transition row `[.5, .5, 0]`, x = 1000. The filter
  reads it and puts the posterior on state 1 (1.0; state 0 is 1,000 nats below), so the joint `p_k pi_kl f_l / sum` is 0.5 in cells
  (0,1) and (1,1). `step_in` and `step_in_stabilized` (hmm.rs, `let top = logf.iter()...max`) scale the densities by the largest
  of ALL states, also one with `pred = 0`, so past 745 nats every reachable density is 0, `z = 0` and the counts lose the row
  while the states, `n_eff` and `p` take it. The smoother had this fault and was cured (`read_into`'s `top_f`, over `pred > 0`).
  Seen on a wheel: `hmm(features=["x"], n_components=3, precision_prior=1e-3, covariance_type="diag", transition_prior=0,
  transition=[.5,.5,0]*3, means=[0,1,1000], covs=[1,1,1], params="t", half_life=inf)` on x = 1000, 1000, 0.5: `predicted` stays
  [.5, .5, 0] on rows 2 and 3 with `filtered` [0, 1, 0]; it should be [0, 1, 0]. The same lines are in v2.2.0.
  It needs a transition of exactly 0 (`transition_prior = 0`, or a given or learned 0).
  Fix in the library (its own task): take `top` over `pred[l] > 0` and cap each term at `(v - top).min(0)`, in both steps.
  In the test now: do not assert the zeros. Either leave the test out until the fix, or assert after it that cells (0,1) and (1,1)
  are 0.5 and the rest 0. The older `hmm.rs:5124` `a_row_the_chain_cannot_reach_teaches_the_counts_nothing` pins the same thing
  (`p~ = [1, 0]`, so its joint is 1 in cell (0,0)) and changes with the fix: `a` gains 1.0 there. Then `if z > 0.0` guards nothing
  a read row reaches, so its mutants need another look.
- optional, a doc fault: `st:334` `(0.0, [2.0, 2.0, 2.0], false)` says a cut of 0 is not due when the ratios are equal. The code does
  that and it is sound (equal ratios scale the whole prior by one factor inside tau), but `set_spread_cut`'s doc says "0, a move on
  every row". Change the doc to "0, a move wherever the ratios differ at all".

Known already, not new: the indefinite prior with a zero diagonal (PLAN 999 and 1044a, the same fault filed twice) is the one mutant
left, `scale > 0.0` -> `>=` in `check_psd_prior`; and the division by zero with no features (1044b).

## Lists: false entries

- must: `eq:5674` (`Hmm::smoothed_read`, `-` -> `/`, "a read that fails or is withheld leaves every output NaN"). False on an
  ordinary row: under a `target`, a row whose target is null has `loglik` NaN (`sw_read_into`, "No evidence") and finite smoothed
  values. At k = 2 the slice starts at 9/2 = 4 and takes in `loglik` (slot 5); at k = 3, 12/3 = 4 takes in slot 7. So the mutant
  reports the row as not smoothed. Seen on a wheel: `target="y", order=0, n_components=2, smooth_lag=2`, a null y of weight 1 at row
  40: `loglik` null, `smoothed_state*` given, `smoothed_for` 38. Delete the entry and add that row as a test: `emitted == [true]`
  and its label that of the row two before.
- must: `eq:5807` and `eq:5814` (`EwCovSpherical::update` and `update_mean_only`, `b > 0.0` -> `>=`, "a mean and its low part that
  already sum to it"). `comp::add` is exact only where the step is smaller than the mean; else `hi + lo` can round to another `hi`.
  One feature, rows -4.1 then -47.2 at weight 1, no decay: `hi = -25.65`, `lo = -3.552713678800501e-15`; a third row of weight 0 at
  lam 1 leaves it, and under the mutant `hi = -25.650000000000002`, `lo = 0`. On standard normal rows 0.6% of states are like
  this (3,769 of 600,000). `learn_stabilized` calls `update` with weight 0 whenever a posterior underflows to 0. Delete both and
  add the test: after those two rows, `update(&[7.0], 1.0, 0.0)` and `update_mean_only(...)` leave `means()` and the serialized
  state to the bit.
- must: `eq:5842` (`Stabilized::observe`, `ei > cap` -> `>=`, "at `e = cap` ... `r` is 1"). At `cap = 0`, `e = 0` it is
  `sqrt(0/0)`, NaN, and the coordinate's cross products become NaN for good. `psi`'s floor is `2^-100 * top`, which underflows to 0
  once the largest tracked variance is under about 3e-294, and a constant feature then has `psi = 0`. Unit test: `plain(3).with_pooled()`,
  `seed_with(&[0.0, 1e-300, 1e-300], &[0.0; 3], 4.0)`, `eo = vec![0.0; 3]`, `observe(1.0, 1.0, &[0.0, 1e-300, 1e-300])`: `cross()`
  stays `[0; 3]`; the mutant gives NaN in (1,0) and (2,0). A model reaches it: `full`, a constant feature beside one of size 1e-150
  reads every row on a wheel. Delete the entry and add the test.
- must: `eq:5702`, `5709`, `5716` (`Hmm::seed_stabilized_with`'s three `n_eff() == 0.0` guards -> `false`, "0 times a finite
  variance"). The code's own comment says the guard is there because `0 * inf` adds a NaN. Under a shape the value is `var / g`,
  `g` the given variance. A state file of schema 61 to 67 (all still loaded) goes through `stabilize_loaded`, where a state of weight 0
  (a gap that underflowed it) with var 1 and g = 1e-310, or var 1e200 and g = 1e-150, gives infinity: the mutant's pool is NaN and
  `seed_with` refuses it, so the scale is not seeded. Delete the three and test through `stabilize_loaded(2.0)` on a `given` model of
  each form (full at 2 features, diag, full at 13) with unequal `covs`, one state's `g` tiny, its variance grown and its weight
  decayed to 0: `scale()` is the other state's. If a form cannot be built, keep its entry and say "but for a state of schema 69 or
  earlier whose variance over its given one overflows". `eq:5695` (the spherical `w > 0.0`) stands: no state that old is spherical,
  and a new one's given state has `var / g = 1`.

## Lists: right to keep, reason wrong

- optional: `eq:5681`, `5688` (`Hmm::update_states`, `solve_failures += 1`): the stated reason does not carry (a pivot and its step both
  0 fail the factor too, with nothing past any number). The true one: `update_states` never meets a factor form outside a test.
  A `full` model that learns `m` and `c` without a conjugate prior always has `stabilized`, which steps through
  `learn_stabilized`; the factors reach here only under the test switch `NO_PRIOR`. Write that.
- optional: `eq:5730` (`EwFactor::update`, `b > 0.0`): "with `w > 0` here" is not so, `update` goes on at `w = 0` with weight held. Add
  "or at `w = 0`, where `a` is 1 too".
- optional: `eq:5835` (`set_spread_cut`, `lo > 0.0`): true at `lo = +0`; at `-0.0` it is `2 tau / sqrt(-inf)`, NaN, so no move where the
  original moves. I found no matrix that gives -0.0. Add "`+0`".

Every other entry the range adds or changes was read against the code and I found no input that breaks it: `Hmm::build`'s two,
`learn_stabilized`'s cap, `factor.rs`'s other one, `options.rs`'s three, `smooth.rs`'s seven (a sum of 0 becomes NaN and is refused later;
`read`'s returned flag is dropped by both callers), `refresh_target` and `refresh_corr` (`prior_rows` is above 0), the tolerated
`FORGOTTEN` pair and `lift_sigma`'s loop, and the reworded `iterated_step` entries, which now say what REVIEW-d.md measured.
Counts agree with docs/TESTING.md: 638 equivalent, 151 tolerated entries. Lower them by each entry deleted. No duplicate entry.

## AL's answers to REVIEW-d.md

- The false entries are gone and `nl` `the_iterated_step_ends_on_a_mode_of_a_hard_row` holds them. I recomputed the modes from the objectives:
  0.7697, 14.7203, -11.5765, -7.2911, 0.96786, and (sqrt 2 - 2)e15: all right, each objective has one mode in the range scanned.
  Its doc says "with two modes"; none of the six has two there. optional: drop those words.
- The test that passed on the clipped index is removed; the fault itself and the late level (PLAN 1029) are open in the library. The entry
  for `let cc = ...`, `&&` -> `||` is deleted, so that mutant survives until 1029 is fixed. Expect it in the report.

## 5. Weak

- must: `nl:1802` `a_prior_aged_away_within_the_row_still_names_its_reason` asserts only inside `if row.pred.iter().any(is_nan)`, so it passes if
  no row is NaN. It is what replaced the entry for `self.wj[j] > 0.0` -> `<`. At `i == 4` assert first that every `pred` is NaN,
  then that `withheld` is not `None`; if row 4 is not NaN, the test shows nothing and needs another input.

## 4. Fragile

None found. Exact equalities are on dyadic numbers, square roots or copies; everything through `powf`, `exp` or `ln` has 1e-12 or more.
No test is slow or timed.

## 6. Names and comments

2: `hmm:431` (above), the "two modes" of the hard rows.

## Merge

- must: the wave already has a different `crates/rheon-core/src/hmm/mutant_tests.rs` (batch H, declared in hmm.rs with `#[path]`). Both
  define `cfg`, so do not join them: add this one under another name, such as `hmm/definition_tests.rs`, with its own `mod` line, and
  name it for the libm audit as `mutant_tests.rs` is.
- must: the lists are split on the wave: these entries go to `scripts/mutants_equivalent/rheon-core-hmm.toml` and
  `rheon-core-kalman.toml`. Leave out caught-*.txt, survivors-*, BRIEF.md and strip_tests.py.
- The branch's last commit says rheon-core's tests were still running, and clippy fails at bandit.rs:1485 and rcov/spot_tests.rs:273,
  which the range does not touch. Run both.

## Recomputed apart from the crate

The 8 byte counts (chain 648 and 288, span 560 and 920, the smoother's two, the 48-byte warm-up row, the regression's), CAP and KAPPA,
the six hard-row modes, the asymmetry at the tolerance to the bit (1.000000000001e-12 is it), the 4 spread cuts from their eigenvalues,
the factor's 2 weighted means and the spherical one, the slot numbers of `loglik` at k = 2 and 3, the joint of `hmm:431`.

## Not done

No Rust built or run, no mutant run: the mutants were judged by reading and, for the pair arithmetic, a Python port. The NaN of
`eq:5842` in a whole model and the overflow of `eq:5702` to `5716` were reasoned through, not run.
`survivors-bd.txt` and `caught-bd.txt` were not checked line by line.
