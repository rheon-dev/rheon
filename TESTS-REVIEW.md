# Review z: `0ab74ae5b..5ffc7eeef` (kalman's modules, margbins)

Read by git at 5ffc7eeef. Nothing was built or run: "port" below is a numpy port of the dense distinct-half-life
discount, `z/port.py`. Line numbers are 5ffc7eeef's. D = `crates/rheon-core/src/kalman/discount.rs`,
E = `crates/rheon-core/src/kalman/discount/eigen_tests.rs`, EQ = `scripts/mutants_equivalent.toml`,
TO = `scripts/mutants_tolerated.toml`.

## Must

1. EQ:4893 (D:898 `f.is_finite() && f > 0.0`, `&& with ||`): FALSE. The reason says an infinite factor's row sum is
   "infinite or NaN and passes no finite cap". A NaN row sum (`inf * 0`) fails `row_sum > inf_norm`, so it is skipped,
   `inf_norm` stays under the cap and the shortcut is taken with `f = inf`. Input: distinct half-lives, dense form, a
   covariance with zero off-diagonals, a gap past 2048 half-lives of a slot. Port, `P = I`, half-lives [1, 2], d 3000,
   cap 4: the code gives diag(4, 4), the mutant [[inf, NaN], [NaN, inf]].
   Change: delete the entry; add to E a test on
   `plain(vec![1.0, 2.0], diagonal(&[1.0, 1.0]), 3000.0, 4.0)` with `run::<false>(&case, None)`, wanting 4 on the
   diagonal within 1e-11 and 0 off it; run the mutant against it.
2. TO:1371 (D:1341 `same_r &= r_i == r0`, `== with !=`, "rounding"): FALSE. The reason covers equal reversion half-lives
   only. With distinct ones the mutant leaves `same_r` true and gives every slot the first slot's rate: at half-lives
   30 and 15 and d 3, slot 2's variance is off by the factor 2^(6/30 - 6/15) = 0.87. The branch's own `caught-ad.txt:1472`
   lists this mutant as caught. Change: delete the entry.
3. TO:1293, 1302, 1311, 1319 (D:948 `fp * r + fp`, `+ with -` and `* with /`; D:950 `diag_max > 0.0`, `> with ==` and
   `> with <`), "input-bound": the kind is wrong. "A variance above 1e140" is inside the documented bound (values to
   1e100): targets of 1e70 and more with an absolute noise give it. Port, `P = 1e200 [[1, .5], [.5, 1]]`, half-lives
   [1, 2], d 800, cap 4e200: the code gives 4e200 on the diagonal; under `==` and `<` the clamp is 1e70 and `F P F` overflows.
   Change: add that case to E (`plain(vec![1.0, 2.0], ..., 800.0, 4e200)`, dense), run the four against it, and delete each
   entry it catches. For the two index mutants I did not work out the result; if one survives, give it a new reason.
4. TO:1329, 1339 (D:960 `exact &= f.is_finite() && f == fs`, `&= with |=` and `&& with ||`), "input-bound": the kind is
   wrong. "A variance below cap/1e140" is inside the bound: an unstandardized feature of 1e70 and more has it. Port,
   variance 1e-150, half-lives [1, 2], d 3000, cap 4: the code gives 1e-10, the mutants inf or NaN. The code is itself
   wrong there (Kind 3 below), so do not pin 1e-10: say in both reasons that the PLAN task for that fault settles them.
5. `crates/rheon-core/src/kalman/innovation.rs:423` `no_platform_math_library_is_called`: it scans the source up to the
   first `#[cfg(test)]`, which is now the counter at line 364, inside `scoring_copy`, no longer the test module. Lines
   364-416 are not scanned; they call nothing today. Change: split at `"#[cfg(test)]\nmod "` or at the first
   `#[cfg(test)]` that starts a line (`"\n#[cfg(test)]"`).
6. E:701, 787, 810: three tests ask for bit equality with a factor from the platform's `.exp2()`, where the code uses
   `libm::exp2`; the powers include 0.25 and 0.5. Change: `libm::exp2(d / (2.0 * h))` (at 810, `6.0 / (2.0 * h)`).
7. The branch adds its working files at the repository root: `BRIEF.md`, `strip_tests.py`, `caught-ad.txt`, `caught-z.txt`,
   `survivors-ad.txt`, `survivors-z.txt`, `equivalent-ad.txt`, `missed-ad.txt`, `suspect-ad.txt`, `timeout-ad.txt`,
   `tolerated-ad.txt`, `unviable-ad.txt`. Its brief says they are not for merging. Change: `git rm` all twelve.

## Kind 3: a fault in the crate

D:950-960 and what follows (dense form, distinct half-lives). Each slot's factor is clamped to `f_lim`, at most 1e70.
After a gap long enough to clamp, a direction still under the cap is left at the clamped result, not returned to the
cap, though the module says a long silence returns `P` to `cap I`. Port, half-lives [1, 2], cap 4:
variance 1e-150 at d 3000 gives 1e-10; 1e-142 at d 1000 gives 0.01; 1e-200 at d 800 gives 1e-60 in the first slot;
each should be 4. It needs a variance under about 1e-140 of the cap and a gap past about 466 half-lives, so features of
about 1e70 and up, unstandardized. One shared half-life is right (`cap_eigenvalue`). No test here pins the wrong value.
Change: a PLAN task, starting with the first case as a failing test against the crate, since only the port shows it.

## Optional

- EQ:4828 (D:702 `sg <= 0.0 || !sg.is_finite()`, `|| with &&`): "whatever `s`" holds only without pinned slots. With them
  `s` also multiplies the pinned coupling: in 2000 numpy cases of a zero singular value, 1786 differed in their last
  bits. Move it to TO as "rounding", with that reason.
- EQ, `if f2.is_finite() && f2 > 0.0 {`, `&& with ||`: holds, but the reason is garbled. Say that the step runs only under
  a finite cap, which every caller checks.
- TO:1275, 1285 (factor form's `exact`): "a variance below cap/1e280" can just be reached inside the bound, by a
  feature of 1e100 at a weight of 1e100. Say so in the reason.
- `crates/rheon-core/src/kalman/discount/legacy_tests.rs:264` `a_transition_past_undoing_leaves_the_covariance_finite`
  asks only for finite numbers. Assert values: slot 0 (2^1200 overflows) is discounted and not undone, slot 1 is undone.
- `crates/rheon-core/src/kalman/horizons/mutant_tests.rs:168` `a_forecast_is_the_read_of_a_row_that_much_later` makes
  about 86,000 model clones and steps by my count. Not timed: time it in a debug build, and mark it extended if slow.

Names and comments (kind 6): about 3, not listed.

## Joining `wave-2026-12-23-4`

- No test here pins behaviour that PLAN 901 or 904 changed: none reads the noise gate or the error inflation. The wave
  changes none of discount.rs, forms.rs, horizons.rs, innovation.rs, smooth/span.rs.
- `crates/rheon-core/src/kalman/smooth/mutant_tests.rs:254` `a_restored_smoother_has_its_filters_shape`: the wave's
  `is_valid` also accepts a break's slot (`g` empty). By reading, the `"a slot's kk"` case is still refused, as its `g`
  is not empty.
- `git merge-tree` reports four conflicts:
  - `crates/rheon-core/src/margbins/mutant_tests.rs` is a different file in each branch. Keep both: rename this range's
    file and its `mod mutant_tests;` (`margbins.rs:4197`), and leave one declaration of each.
  - `scripts/mutants_equivalent.toml` is deleted in the wave. Move this range's entries to
    `scripts/mutants_equivalent/rheon-core-kalman.toml` and `rheon-core-margbins.toml`.
  - `scripts/mutants_tolerated.toml`: keep both sides' entries.
  - `docs/TESTING.md`: recount the 553, 135 and 130 it states after the merge and the deletions above.

## Kinds 1, 2 and 4 otherwise

- Kind 1: outside tests the range adds only `#[cfg(test)]` lines: module declarations and three counters (forms.rs,
  innovation.rs, smooth.rs). No behaviour moves. Must 5 is their one side effect.
- Kind 2: none found.
- Kind 4: Must 6 only.

## Checked, and not read

- Read: every test file the range adds, every entry it adds to EQ and TO. Entries not named above held.
- Recomputed, by script (`z/nums.py`) or by hand, all right: over 25 expectations, from the discount tests (cap and singular
  value cases, the 1e155 fallback, 2^(1/4), 2^(1/2), 2^(1/8), 2^448, 2^200, the row-sum bound of 12), innovation (the
  log-likelihood at 1e200, offsets), horizons (mean noise 2.125), smooth (bytes, the gain repair's definite and
  indefinite cases), span (three closes) and margbins (five means, three sums of squares, warm rows 63 and 1000).
- Not read: the bodies of the wave's own kalman and smoother tests (names only); older tests outside the range;
  nonlinear.rs beyond a grep. I did not check the wave's per-module lists for duplicates of these entries, nor that
  each mutant the branch calls caught is caught.
