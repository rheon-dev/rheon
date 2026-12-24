**From the coordinator.** A second reader's findings on batch V (c632533d5..d449ed750). On this branch, in one commit: a test that kills each of the four mutants whose list entry is false (the input is given), the two missing `columns`, and the optional items you agree with. Leave the lint items and the merge of the lists to the coordinator. Then go on with batch BC. Delete this file in that commit.

---

# Review of batch v, c632533d5..d449ed750 (against wave-2026-12-23-4)

Production code: `#[cfg(test)] mod` declarations, and in `special.rs` `CmEbConst::bound`'s bisection loop
`#[cfg(test)] gamma::costs::step();`. No release behaviour can move.

## Lists: false entries

- must: `scripts/mutants_tolerated.toml:2255` (root.rs `itp_point`, `- slack` -> `+ slack`, col 32). "None takes more
  evaluations than its bound" is false: the mutant withholds a root. Input: `f(x) = if x < 0 { -1.0 } else { 1e-10 }` on
  `[-7, 1]`, increasing, `tol(2^-20, MIN_REL_TOL)`: the crate solves it in 25 of 27 evaluations, the mutant returns
  `BoundReached`. (Port of root.rs; 2,662 of 400,000 adversarial solves do it.) Delete the entry, add the row as a test.
  The two col-44 entries stand, and so does the solver: 0 of 18,000,000 adversarial solves each.
- must: `scripts/mutants_equivalent.toml:5847` (bocpd.rs `log_predictive_full`, `_ => (kn + 1.0) / kn / dof`, `+` -> `-`).
  "Taken only where kn-1 and kn+1 are both kn" is false: a large `dof` takes the arm at an ordinary `kn`.
  Input: d = 2, prior_nu 4e305, prior_kappa 1, a run of weight 1e4 (`validate` accepts it): scale 2.50025e-306 against
  2.49975e-306, log density at the mode -10.35527 against -10.35507. Delete the entry, add the test.
- must: `scripts/mutants_tolerated.toml:2053` (gamma.rs `ln_gamma_q`, `c.abs() < TINY` -> `==`). "None came" is false:
  `ln_gamma_q(7.6875, 2.9375)` cancels `c` to exactly 0. The crate gives -0.0150402261860333 (mpmath, to 2e-13
  relative), the mutant NaN. Delete the entry, add the row beside the `a = 7/4` one, tolerance 1e-12.
- must: `scripts/mutants_tolerated.toml:1611` (bocpd.rs `s.is_normal()` -> `false`): "at most 2 ulps" holds only over the
  range drawn. At prior_kappa 1e-320 (accepted) and dof 1e13 the scale is 1e307, the mutant's infinite, and the row is
  refused. Test it, or state the range as the reason.

## Lists: `columns` missing, so a caught twin is excused

- must: `scripts/mutants_equivalent.toml:6097` (root.rs `surely_positive`, `>` -> `>=`): add `columns = [7]`. Col 41
  (`y > e`) is real, and `a_value_at_its_error_bound_names_no_side` kills it.
- must: the `gamma_pq` entry on `if d.abs() <= s.abs() * EPS * 0.5 {` (`*` -> `/`): add `columns = [41]`. Col 35 is real.

## Lists: the rest

- optional: `scripts/mutants_equivalent.toml:5773` (`warming_up`): the reason needs `k >= 1`; at `k = 0`, `dof = 0` the
  mutant's edge is NaN. No stream found that reaches it.
- `docs/TESTING.md:1861,1878`: 658, 225 and 217 are right today; they fall with each entry deleted.
- Every other new entry read: no input found. Rerun: ln Γ(1) and ln Γ(1+1) are +0 to the bit (port of libm's log and
  log1p); the series' 2ε stop, 0 of 30,000,000 differ; beta_cf's floors, no zero on small grids; the sizes given for
  trigamma, ln_1p_minus_u, c3, g3 and the Hankel terms are right.

## Gate on the wave

- must: clippy (`-D warnings`) will refuse, by its rules as I know them (not run; the wave's e82cbc4f5 cleared the same
  kinds): `gamma/value_tests.rs:51,454` (0.693_147_180_559_945_3 is LN_2, approx_constant); one digit too many at
  `gamma/value_tests.rs:253` and `cm_eb_tests.rs:58,80,115` (write -0.692_881_254_399_696, -3.288_182_327_318_58,
  -2_677.346_690_537_442, 3.912_017_732_043_634); `constraint/mutant_tests.rs:37` (type_complexity).
- must: the merge conflicts in `docs/TESTING.md`, `mutants_tolerated.toml`, `BRIEF.md` and `mutants_equivalent.toml`,
  which the wave split into `scripts/mutants_equivalent/`: move the new entries there. Every entry's line is still on the
  wave; none is there already.
- No test found that would fail on the wave, by reading its qp.rs, dynamic_factor.rs, kalman, pa, rls and model.rs.
- optional: `qp_mutant_tests.rs:20,32`: the comments describe a snap relative to the problem's scale, which the wave
  dropped. The results asserted still hold there.

## Values, fragile, weak

- Expected values: 487 recomputed with mpmath (every table in the five special/ value files and `value_tests.rs`), root's
  84 step points and 3 evaluation counts by a port, qp's optimum in exact rationals. All right to their tolerance.
- optional: `beta/value_tests.rs:105`: the value is x = 0.1's; at the double 0.9 it is 2.232_124_561_106_317e-224, so 555
  of the 1000 units allowed are the row's own.
- Fragile: none found. special/ runs on the libm crate. The bocpd fold test's bits sit 0.07 ulp from a rounding
  boundary, some 40 times the error of `exp` and `ln`; Lanczos uses at most 1% of its tolerance.
- optional, weak: `constraint/mutant_tests.rs:35` checks the sum and the box, not which coordinate takes the rest, though
  its name says the softest; `qp_mutant_tests.rs` `a_result_called_converged_is_the_optimum` passes on any status but
  Converged; `health.rs` `aged_tests` asserts only finite.
- libm audit: no new test file is misnamed.

## Product faults

None found, and no test pins a wrong value.

## Not done

Nothing built or run in Rust, clippy included. Not remeasured: the sizes given for beta_inc_inv, gamma_inv, ndtri_ln,
ndtri_lower, f_sf, student_t_isf's switch, the beta switch, and kalman's leverage. qo's 189 rows, leaf_linear's 8ε/16ε
and kalman's `live` thresholds were read, not recomputed.
