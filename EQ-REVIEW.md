# Batch EQ: the reading so far, and what is left

garch/fit.rs and own_size.rs are read: the two musts below, and the optional ones you agree with. Still to do: rls.rs's 43 mutants. Your branch is merged when all is done, so take the working files out in the last commit (BRIEF.md, EQ-REVIEW.md, caught-eq.txt, survivors-eq.txt, strip_tests.py). The new test was not compiled: run it, and its mutant. Push "Done: EQ".

---

# Review b, batch EQ: ee5cac675..9c4e23cad (own_size.rs 66, garch/fit.rs 70), merge base 7f294ec9c

The batch is NOT done: the 43 mutants of rls.rs are untested, and 9c4e23cad is still the newest tip of refs/vm/survivors-b. The two finished modules can be merged.
Must 2, optional 2. No fault found in the crate. Nothing built or run in Rust. Scripts: eo-eq/dse.py, dse2.py, lik.py (the functions ported to doubles, checked by mpmath).

## Must
1. scripts/mutants_tolerated/rheon-core-garch.toml, `figarch_d_se`, `* with /`, column 30 (kind "tie") | false. The reason covers `β` or `φ` picked first. Where a unit diagonal is off 1, `ω` can be the first pick (its scaled
   entry is 1 + 2^-52 at an information of 1.1e160). `β` and `φ` are then left in that order, and the mutant compares `c[0]`, `ω`'s old pivot, with `φ`'s: it takes `β` whatever its pivot. A small `β` pivot taken
   before `φ` keeps the direction that should be left out. Below, the error is 1 and the mutant's 1.673, not 2e-5 apart. Delete the entry and add to garch/d_error_zero_tests.rs (and widen its first line to
   "FIGARCH's standard error of `d` at the ends of the doubles."):

   ```rust
   /// The directions are taken largest pivot first whatever `ω`'s unit. `β` is
   /// `ω`'s copy but for `2·10⁻¹⁰`, over the floor, and keeps `0.56·10⁻¹⁰`
   /// beside `φ`, under it: `β` is left out, and `d`, which `ω` and `φ` tell
   /// nothing of, keeps an error of 1. At `ω`'s information of `1.1·10¹⁶⁰` its
   /// square leaves the doubles and its scaled entry rounds to over 1, so `ω`
   /// is the first direction taken.
   #[test]
   fn the_order_of_the_directions_does_not_hang_on_omegas_unit() {
       for w in [1.0, 1.1e160_f64] {
           let mut h = [0.0; 16];
           (0..4).for_each(|i| h[i * 5] = 1.0);
           h[0] = w;
           let r = (1.0 - 2e-10_f64).sqrt() * w.sqrt();
           for (i, j, v) in [(0, 3, r), (1, 3, 1.2e-5), (2, 3, 6e-6)] {
               (h[i * 4 + j], h[j * 4 + i]) = (v, v);
           }
           assert_eq!(unit_diagonal(&h, 4, 4).unwrap()[0] > 1.0, w > 1.0);
           let got = figarch_d_se(&h, 1.0);
           assert!((got - 1.0).abs() < 1e-9, "{w:e}: {got}");
       }
   }
   ```
   The port gives 1.000000000018 and 1.0; the mutant 1.000000000018 and 1.6733. `sqrt` is correctly rounded everywhere, so it is portable. The matrix is positive definite.
2. Repository root: BRIEF.md, caught-eq.txt, survivors-eq.txt and strip_tests.py must not be merged.

## Optional
- same file, `figarch_likelihood_eval`, `> with >=` (kind "tie") | the reason and its size, 1e-10 of a variance, are true, but the tie can be built, against that kind's definition: at `ω = 1e10 · 2^-37` and a return of 512
  both sides are 2^-37 to the bit. The code's comment keeps a weight "under" the line and is silent on it. To hold the strict side instead, delete the entry and give held_weight_tests.rs's table its own `ω`:

  ```rust
      // At a return of 512 the part is 1e-10 ω to the bit, and is not past it.
      let tie = 1e10 * 2f64.powi(-37);
      for (omega, far, zeroed) in [
          (0.1, 100.0, false),
          (tie, 512.0, false),
          (0.1, 2e3, true),
          (0.1, 1e4, true),
      ] {
          let theta = [omega, 0.1, 0.2, 0.1 + 0.2];
  ```
  (the assertion on `theta` moves into the loop). The two readings part by 2.2e-11 there, against a tolerance of 1e-13.
- held_weight_tests.rs, `want` | the weights' recursion is the code's, but it is the definition, and the variances are summed another way. Say in the comment that `λ₁` is formed in the code's order, `d − β + φ`: another
  order rounds otherwise. Fine as it is.

## Checked and fine
- Production: `#[cfg(test)]` module lines alone, in fit.rs and own_size.rs.
- held_weight: at 100, 2,000 and 10^4 the readings part by 7.5e-13, 3.0e-10 and 7.5e-9 (relative), and doubles are within 2.6e-16 of mpmath, so both assertions have room on any libm. The part of a variance is
  2.8e-13, 1.1e-10 and 2.8e-9, against 1e-11.
- d_error_zero: 5e-151, and 1e320 past the doubles; "no error at all" is what the function says of a scale of 0 too.
- No test pins a wrong behaviour.

## Merge with wave-2026-12-23-4 (at 6f051bfd6)
- garch/fit.rs, own_size.rs and the three new test files: take the batch's. The wave changed nothing there, and no name is taken.
- robust.rs, robust/ and both robust lists (batch CL, in this branch's history): conflicts in robust.rs and the two lists; take the wave's whole. It has every entry and test the branch has, corrected, and 15 and 12 entries more.
- mutants_equivalent/rheon-core-garch.toml: the wave's (two stale `collinear` entries dropped).
- docs/TESTING.md conflicts: take the wave's and recount: equivalent as it is, tolerated + 1 with must 1 done, + 0 with the first optional too.
- EO appends to the end of the same tolerated file: keep both blocks.

Recomputed (28): own_size's 14 answers; the three likelihoods under both readings and their three parts; the two errors of `d`, the tie, and the two lines of thresholds.
Names and comments that do not state the behaviour: 0.
Not read: robust.rs's tests (batch CL, reviewed in REVIEW-b-cl.md), rls.rs, and the tests in place that the batch says catch 101 of the 136.
