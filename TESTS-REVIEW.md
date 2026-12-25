# Review a3: 731769573 against 00b97dbd2 (read by git, nothing built)

## Must
- garch/series_as_tests.rs `a_start_is_made_exact_on_its_set_unless_targeting` (`assert_eq!(start(true), off)`, `off = [0, -1e-17, 0.9]`):
  fixes a targeted start that keeps `α = -1e-17` as the right answer. `exact`'s own doc (series.rs, GARCH-12) says why no start may: a weight a hair
  below 0 times a squared return near 1e200 makes the variance negative; the targeted step does clean the pair (`stationary`).
  What the code means to exempt is `ω`, a moment under targeting.
  Change: call the non-targeted case with `off` as now; call the targeted case with `[0.0, 0.1, 0.9]` and expect it back unchanged
  (the non-targeted start of the same vector gives `[4e-6, 0.1, 0.9]`). It still notices `!` deleted from `if !cfg.variance_targeting`.

## Kind 3 (possible fault behind the item above, small)
- series.rs `settle`: under variance targeting the start's `(α, β)` is not passed through `stationary`, though every later step's is.
  `HalfSpaces::project` pushes the bounds back in turn, the sum last, so by reading it can leave a coordinate about -5e-17 where
  a bound at 0 and the sum bind together. I did not find an input that does it. `α` at 0 is withheld (`se_ok`), which leaves only the
  corner `β = 0, α = 0.9999`, until the first step. Worth one line (`stationary` on the pair, `ω` left alone), not a hurry.

## Optional
- ewridge/iteration_limit_tests.rs, `counts_each_stopped_solve`: of the stopped solve it asserts only finite values, and its comment says "keeps the
  point it reached". Known: the point is feasible. Add, for each slot, `beta[off..].iter().all(|b| b.abs() <= SIDE + 1e-12)`.
- garch/series_as_tests.rs `a_point_the_metric_leaves_outside_is_pushed_back`: asserts only that the point is in the set, where the value
  is known: the minimizer is (0.9999, 0) (both constraints active, multipliers 0.0047 and 0.0056, recomputed). Add
  `(y[0] - (1.0 - 1e-4)).abs() < 1e-9 && y[1].abs() < 1e-9`. Its first assertion (`own[1] < -1e-12`) needs today's Dykstra rounding: plain
  arithmetic, no fused operation, so it is the same on every platform, but a better projection would fail it; say so in the comment.
- `egarch_bins_and_the_inputs_means_take_each_rows_weight`: the expected bins come from `guard::bin`, the function `learn` calls. Write the
  indices: `z = 1, 3, -3` are bins 36, 44, 20 (64 bins of 1/4 on [-8, 8)).

## Equivalent entries (5 added, none tolerated): all hold
- `start`, `> with >=`: `gone` is 0; the empty sum over `forward` is ±0 and `w_sum >= 0`, so `w_sum` keeps its bits. `forward` is at least 1/2 by
  `decay_step` and `decay_shape`.
- `learn_as`, scratch sizes: recomputed 180, 252, 420 against 105 and 24 against 14; the greatest `n_free` a config can have is 13.
- `exact`, `news > top`: the arms agree at a tie (`top / news` is 1, `top - news` is +0).

## Kinds 1, 2, 4
- 1: outside tests only `#[cfg(test)]`: two `mod` lines, `MAX_ITER_CAP`, and the shadowed `let max_iter` in `solve_qp`. The release build
  is as it was. `#[allow(clippy::..)]` on seven existing tests.
- 2: apart from the bins, two tests take the crate's `dist::scores` and `Filter::predict` as given; what they check is `learn` and `start`, so accepted.
- 4: none found. Tests that need a real fit to start (`garch_rows` seeds 3 and 5, 2,000 rows, data through the platform's `ln` and `cos`)
  have an unknown margin to the start gates: not computed.
- Recomputed (a3/chk.py): the 14 units of `unit_for`; the ridge's two moves (1e-4, -7.8125e-7); the 5 weighted means of `ROWS`; the four
  scratch sizes; `ω`'s two floors; the out-of-set step's minimizer (only the sum active, `ν` 7.9875, no clip); the 76 outside points of 76; the
  pushed-back point; `spd` steps inside the set.
- 6: 0.
- Merge: `wave-2026-12-23-4` also appends its `mod` lines at the end of garch/series.rs. Keep both.
