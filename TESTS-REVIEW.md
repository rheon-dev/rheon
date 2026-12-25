# Review x, batch BO: 5b322e2b5..a649f5693 (fm.rs, 442 mutants)

Nothing built or run. Read whole: fm.rs, both new test files, the list entries, the commit messages.
S = crates/rheon-core/src/fm/mutant_shift_tests.rs, U = .../fm/mutant_state_tests.rs.

## Must
- scripts/mutants_equivalent/rheon-core-fm.toml, entry 1 (`Fm::shift`, `if pair > 0.0` to `>=`) | FALSE. The reason says the slopes are finite before the
  pairs' unit is known. They need not be: infinity times the unit of 0 is NaN, `finite` turns false, and the weights and intercept are left unmoved,
  where the code moves the intercept. Two legal ways: (a) `init_scale` = 1e308, any finite value being accepted: the latents are some 5e153, and with
  two features near 1000 every one of 1000 draws gives NaN (s-bw/slope.py); (b) default settings, half-life 10: 5 rows with a target, then both
  features constant at 1 and the target null for about 10,600 rows: each spread is then some 1e-159, and `coefficients()` reads the latents over it, twice. |
  Delete the entry and add to S:
  ```rust
  /// Before the pairs' unit is known no pair is read, so the weights are the same whatever the latents: here some 1e154, whose
  /// slopes over a move of the centres are past the doubles.
  #[test]
  fn before_the_pairs_unit_is_known_the_weights_do_not_depend_on_the_latents() {
      let fitted = |init_scale: f64| {
          let mut m = Fm::new(FmCfg { n_features: 2, n_factors: 10, init_scale, ..FmCfg::default() }).unwrap();
          for (x, y) in [
              ([1000.0, 1003.0], 1.0),
              ([1002.0, 1001.0], 3.0),
              ([1001.0, 1004.0], 0.0),
              ([1004.0, 1000.0], 5.0),
              ([1003.0, 1002.0], 2.0),
          ] {
              m.step(&x, &[Some(y)], 1.0, 1.0);
          }
          assert_eq!(m.target[0].pair, 0.0);
          m.coefficients()
      };
      assert_eq!(fitted(1e308), fitted(0.01));
  }
  ```
  Make the mutation by hand and see it fail. Count in docs/TESTING.md: three equivalent entries, not four.
- fm.rs, `fn exact(bound: bool) -> bool` (end of file), and S `the_partners_are_read_only_where...` | the new function is itself mutated, and its only call is
  `exact(false)`: "replace exact -> bool with false" gives the same value and loses only the count. The test asserts `exact_rows * 4 < rows`,
  which a count of 0 passes, so that mutant survives and CI's changed-lines pass reports it. A counter that never counts passes too. | Both:
  1. Drop `by_one` and `exact`; count by a statement in the branch, as `factor_held` in glm.rs does, so release code is as it was:
     `LearningRate::InvScaling { power: 1.0 } => { #[cfg(test)] BY_ONE.with(|c| c.set(c.get() + 1)); lr / (1.0 + held / unit) }`, and
     `#[cfg(test)] EXACT.with(|c| c.set(c.get() + 1));` as the first statement inside `if q > 1.0 || !q.is_finite() {`, with `steep(false, partners)` again.
     Keep the text `lr / (1.0 + held / unit)` and `if q > 1.0 || !q.is_finite() {` on lines of their own: list entries name the second.
  2. In the test, run the same stream at `learning_rate: 100.0` as well and assert the count is above 0 over rows 20 to 80: the rate is above 1 there and the
     features' own share about 3, so `q > 1` on ordinary rows and the exact pass must run.
- scripts/mutants_tolerated.toml, entry 3 (`size += ...Blocks`, `+=` to `-=`) | the reason does not carry: "past coefficients or latents near the doubles' end".
  `Blocks` returns sums of squares, `keep² |v|² + step² (|C|² + own² |v|²)`, so latents near 1e154 are enough for its side. The verdict stands, for another reason. |
  Write: "`Blocks` returns a sum of squares, finite or not by itself; adding or taking it differs only where it and the weights' own sum are both past 1e291
  (half an ulp of the largest double) and their sum overflows, which takes weights past 1e291".
- Joining the wave | scripts/mutants_tolerated is a directory there: move the four entries to `scripts/mutants_tolerated/rheon-core-fm.toml`, and set the counts
  in docs/TESTING.md from the joined files. Delete BRIEF.md, caught-bo.txt, missed-bo.txt, survivors-bo.txt, strip_tests.py.

## Optional
- S `a_capped_step_under_a_huge_rate_is_taken` | asserts only `!= 0`, where the value is known: both features are read at z = 1, own share 2, `q = 3η`, so the step
  is a third of the error on each. Assert `(b - 1e10 / 3.0).abs() < 1e-12 * 1e10` for `m.beta[0][1]` and `[2]`.
- S `a_move_that_would_leave...` | comment: "`v² · 0.5 = 1e308`" is `v² · 0.25` (v² = 4e308, the other centre's move 0.25).
- `#[path = "fm/..."]` on both test modules is not needed: fm.rs finds them in fm/. Put the `mod` lines beside `mod tests;`.

## Checked and fine
- Production: `by_one` and `exact` return their argument; no behaviour moves. Nothing else outside tests.
- The other equivalent entries hold. `gains`: at var 0 the unit is set to 0, which it is. `descend`, latents: a unit above 0 is never changed by `gains`. The cap: 1/1.
- The other tolerated entries hold. `q > 1.0` to `>=`: `|S − a v|² <= 2(|S|² + a²|v|²)`, so the exact q is no larger and the cap stays 1. `size += next[0].abs()`
  and the two in `q + slope + size` differ only where the sum itself overflows with each term finite.
- Recomputed by hand or in Python: the ordinary move [4.25, 4, 7]; both overflow cases (level 1e310; weight 2e308 at a level of 7.5e307); the gap row
  (W 14.93, share 0.870, the mutant's square 0.25 of the variance against 3.48); the bound's four outcomes at `ν d² = 1`; `known` at 64 against 11.1;
  the extreme units (variance 1.6e-198 above 1e-200, latents 4e97, weights 6e197); the capped step.
- Platform: `sin` and `cos` give inputs only, or both sides of a comparison; the unit test scales by even powers of 2, which commute with every operation.
  Small sizes, no timing.

## Library
- Low, not in PLAN.md: `Fm::coefficients` / `coefficient_row_into` promise weights "about 0", but `shift` leaves the row as it is where the move is not finite, and
  nothing says so: the intercept is then still the one at the features' means. Input: half-life 10, 40 ordinary rows, then two features constant at 1 for
  about 10,600 rows (1,060 half-lives): each spread is some 1e-159, the slope over both is past the doubles. The weights themselves are then some 1e155 and
  of no use either; past about 1,074 half-lives the spread is 0 and both weights read 0. Found by reading, not run.
