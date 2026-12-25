**From the coordinator.** Correct the "must" points; the rest is optional. Tests and lists only: faults of the library are filed as PLAN tasks,
leave that code alone. Inputs were derived by a port in Python: where the crate differs, trust the crate and say so. Then delete this file and
commit with "Done: AN review" in the message.

# Branch c, batch AN: `git diff 904860c2f da067fbad -- crates scripts`

The range also holds the tail of batch C (the tobit entries' corrections, the hoeffding_tree_regressor and drift tests, to 4184b9c7d).
**Not read: the earlier part of batch C, 0ab74ae5b..904860c2f (tobit, rcov, sarima est tests). No REVIEW file covers it.**
Read by git; nothing was built or run.

## Must

1. **scripts/mutants_tolerated.toml, four false entries**: `replace * with /` on the stopping line, in `SkewTFit::learn`
   (line 1545), `SkewTFit::learn_lattice` (1579), `TFit::learn` (1687), `TFit::learn_lattice` (1722). They have no `columns`, so each
   covers two mutants, and the reason ("moves only where the steps stop", measured at weights 0.01 to 100) is false for both at other
   legal weights. `dec` is proportional to the row's weight `w`:
   - `0.5 / dec <= 1e-15 * w` is true at the FIRST iteration once `w dec >= 5e14`: at `w = 1e9`, for one.
   - `0.5 * dec <= 1e-15 / w` is true at the FIRST iteration for small weights: at `w = 1e-9`, for one.
   The loop then breaks before any step, and the fit never leaves its start. dist_fit.rs hands both functions the raw weights, so
   volumes of 1e9 as weights reach it. Computed for the t at theta0 = (0, 0, 0.2), y = -4, a prior of 40 w and the expected
   information (`dec = 0.55 w`): the original goes on at every weight, the first mutant stops at 1e9 and 2^40, the second at 1e-9 and 2^-40.
   **Change**: delete the four entries and add a test for each function: from one fitted `theta0`, `learn(y, w, 40.0 * w, ..)` at
   `w = 1`, `2^40` and `2^-40` leaves the same `theta` to the bit, and it differs from `theta0`. Scaling by an even power of two is exact
   in every product, quotient and Cholesky root here, and `libm` is called on `theta` alone, so the equality is safe on every platform.
   For the t: theta0 = [0, 0, 0.2], y = -4. The two extreme weights fail one mutant each.

## Optional

2. `the_lattice_informations_tails_are_completed`, dist_fit/t_fit/definition_tests.rs:427 and skewt_fit/definition_tests.rs:430: 4
   cases of 80,002 bins, about 4.5 and 5.8 million CDF calls in a debug build, in the essentials. Mark both
   `#[ignore = "extended: ..."]`, or shorten the sums to +-20,000 bins. Their tolerances are the error measured times 1.5 or 2: say in the comment what the
   error is of (library note 1).
3. mutants_equivalent.toml, the hoeffding `has_shape` `|| with &&` entry: the verdict holds, the reason does not. With no leaf both
   operands of `n_leaves == 0 || n_branches + 1 + n_alts != n_leaves` are true, so the line itself still refuses. Say that in place
   of "refused at the root's index".
4. `TFit::status_lattice` `delete !` is measured only to a location of 1000. Add location over scale of about 1e12, where the bin
   edges round, or say in the reason that it was not measured there.
5. hoeffding_tree_regressor/drift_node_tests.rs:172: "Only the caps about a threshold need the clone" is stale, every cap clones. Delete it.
6. skewt_fit/definition_tests.rs:392 `a_restored_state_is_checked_number_by_number`: add an `eta` just above `ETA_MAX`.

## The rest

- Production code changed: none, only `#[cfg(test)] #[path] mod ..;` in skewt_fit.rs, t_fit.rs, hoeffding_tree_regressor.rs, drift.rs
  and multinomial/restart.rs.
- Tests that pin wrong behaviour: none found.
- Expected values come from central differences, midpoint sums, bin CDF differences and `crate::oracle::solve`, none from the code under
  test. By hand only: the watch scale sqrt(8 eps / 16 eps) = sqrt(2)/2.
- The other entries hold by reading: `* with +` columns 20 and 36, `|| with &&`, `v >= val`, the `*=` loops, the `status_lattice` and
  `shape_status` ties, the 8 scale guards, `watch_step`, `learn_leaf`, the tobit ones, and the two t `shape_box`
  ones (`param_box`, start.rs:175, is its one reader and overwrites entries 0 and 1).
- Names and comments that do not state behaviour: 1 (item 5).

## Library notes (not to be fixed in this batch)

1. The lattice information's (eta, eta) entry is up to 5 to 10% from the binned sum where the step is small beside a far location, the tests'
   own tolerances: t at theta = [-40, 0.4, 0.6], h = 0.5 (1e-1); skewed t at [-40, 0.4, 0.3, 0.8], h = 0.5 (6.5e-2). The tail
   completion reads one score a super-bin. The Wald "identified" verdict reads it.
2. Lattice scoring under its fixed metric can stop at the iteration cap short of the row's maximum where a row weighs much against
   the prior (the tests' comments say so).
