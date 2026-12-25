**From the coordinator.** Tests, lists and test-only counters are yours; library behaviour is not.
- The fault under "Kind 3" is filed as PLAN 1051 and is built by somebody else: do not change `evidence.rs`'s formulas.
- For the final `||` of `mackay_fixed_point`, that build will change the line: restate the entry's reason with the input given below, and name PLAN 1051 in it.
- The bracing of the 13 counters, and `ewridge.rs:2063`, is asked for: it compiles only for tests.
- Every other "must" as written. The numbers below come from a copy of the formulas in Python: where the crate differs, trust the crate and say so in the commit.
- When done, delete this file and commit with "Done: AP review" in the message. Your next batch follows on this branch.

# Second reading, range `593ebd084..be7bb0c80` (ewridge's modules, refit_agree, shrink, spec_ext)

Read by git at be7bb0c80. Nothing built or run in the crate. "Port" below is a Python copy of
`mackay_fixed_point` for one feature (`u/mk.py`, `u/cmp.py`), doubles throughout. Paths are under
`crates/rheon-core/src/` unless given in full.

## Kind 3: a fault in the crate

- **must** `ewridge/evidence.rs:268-272` (and 345-347): with `evidence=True, standardize=False`, a legal stream in large units
  has NO evidence fit where the same rows in small units have one (slope 0, the level alone). With a weak signal `λ` grows by a
  factor each pass, `λ/α` overflows, and the pass returns `None`. The coefficient is on its way to 0.
  Port, n = 100, one feature, centred, x and y of standard deviation (sx, sy), correlation r:

  | r | (1, 1) | (1e30, 1e60) | (1e60, 1e90) | (1e80, 1e95) |
  |---|---|---|---|---|
  | 0.02 | slope 0 to 1e-163, converged | converged | `None` at pass 92 | `None` at pass 85 |
  | 0.05 | slope 0 to 1e-162, converged | converged | `None` at pass 212 | `None` at pass 196 |
  | 0.3 | 0.26905 | 0.26905 | 0.26905 | 0.26905 |

  It contradicts the module's rule that a fit is the same in every unit. Change: first a test on `mackay_fixed_point` with
  `e = [n sx²]`, `vtx = [n r sx sy]`, `yy = n sy²`, `cyy = sy²`, `n = 100`, level 1, r = 0.05 at (1, 1) and (1e60, 1e90): both
  `Some`, slope·sx/sy under 1e-100 at both. Then the fix: a ratio of `+inf` (λ finite, α above 0) is the limit `c = 0`,
  `γ = 0`; return that fit, not `None`. A NaN or negative ratio stays `None`. This is a behaviour change: the
  coordinator's to schedule, with a CHANGELOG entry. `standardize=True` was not seen to fail (port at (1, 1e99) converges).

## Must: ledger entries that are false or whose reason does not carry

- **must** `scripts/mutants_tolerated.toml`, `EwRidge::solve_bounded_with_prior`, `replace *= with /=` (line 1754, kind "tie"):
  FALSE. "The minimum is unique, so a start can matter only through a tie" does not hold for `solve_qp`. Where the free block
  is singular to `cholesky_strict` (a pivot under 1e-13), `solve_subproblem_psd` takes a minimum-norm step FROM THE START, so
  the start's null-space part stays in the answer. `prior_weight` need only be finite and above 0.
  Input: two identical features of standard deviation 2, no ridge, `prior_weight = 1e-14`, total weight 10, `cov(x,y)/sd = 1`,
  prior slopes (3, 0), wide box, first solve. Arithmetic of that step in Python: the crate gives slopes (1.75, -1.25), which is
  right (sum 0.5 from the rows, difference 3 from the prior); the mutant gives (0.625, -0.125).
  Change: drop the entry and add that case as a test for both the centred arm and the through-origin arm, wanting
  `b0 + b1 = 0.5` and `b0 - b1 = 3` to 1e-9. (Computed from the code's formulas, not run in the crate.)
- **must** `scripts/mutants_tolerated.toml:1744`, `mackay_fixed_point`, final `||` with `&&` (kind "input-bound"): the reason is
  FALSE. The overflow needs no residual sum near the largest double; `λ` grows as above. Port: n = 100, sx = 1e60, sy = 1e90,
  r = 0.0747604: finite at the top of pass 499, `λ = 3.2e128`, `α = 9.9e-181`, ratio `inf` after the loop, so the crate gives
  `None` and the mutant `Some` with slope 0. 93 of 200001 evenly spaced r in [0.005, 0.1] do it. Change: with the fault above
  fixed, this line changes too; drop the entry and settle the new line. If the fault is not fixed now, use the r above in a test
  (search a few hundred r near it, since the hit depends on the last bits), or restate the reason with this input.
- **must** `scripts/mutants_equivalent.toml:5259` and `5268`, `solve_evidence_combo`, `inv_d[m]` and `shrink_d[m]`, `> with >=`:
  the reason is FALSE. `den = 0` also comes by underflow, with `standardize=False` (which keeps every column). Port: n = 100,
  sx = 1e-82, sy = 1e81, r = 0.3: `α e` underflows to 0, so `γ = 0`, `λ = 0`, slope 3e162, converged, `den = 0`. The crate
  then has `inv_d = 0`; the mutant's is `1/0 = inf`, `sigma` is not finite and the target is skipped. For `shrink_d` the mutant
  has `0/0 = NaN` and the support is NaN where the crate's is 0.
  Change: drop both entries and add one test through `solve_evidence_combo` on such rows: the slot is `Some`, `support` is 0.
- **must** `scripts/mutants_equivalent.toml:5209`, `huber_half`, `(rho > 0.0 && rho.is_finite())`, `> with >=`: the mutant is
  equivalent but the reason is false. `m_rho` sums `(v·ψ)·ψ`, which underflows to 0 at legal weights: weight 1e-100 with
  residuals near 1e-130 gives `rho = 0`. Change the reason to: "`rho` is 0 only where `(v ψ) ψ` underflows; then
  `covariance` has a scale of 0 and returns `None`, so the halves do not agree, as they do not for `None` here".

## Must: braceless `#[cfg(test)]` statements in library code (13)

`tests/libm_audit.rs` skips the code after each. None of these files calls `libm::` today, so nothing is hidden yet.
Change each to `#[cfg(test)] { ... }`:

- `shrink.rs:736` `lane_row(0);`, `:750` `lane_row(1);`, `:764` `lane_row(2);`, `:841` `pass_taken(1);`, `:855` `pass_taken(0);`,
  `:894` `pass_taken(2);`, `:1371` `diag_pass(1);`, `:1390` `diag_pass(0);`
- `refit_agree.rs:482` and `:485` `BAND_PASSES.with(...)`
- `ewridge/relative.rs:161` `LANE_ASSEMBLIES.with(...)`
- `ewridge/settle.rs:479` and `:510` `REUSED_COPIES.with(...)`

Older than the range, same fault: `ewridge.rs:2063` `unread::SOLVED.with(...)`.

## Must: kind 4, fragile

- **must** `ewridge/settle/mutant_tests.rs:61`, `:121`, `:130`: `0.5f64.powf(d / HALF_LIFE)` is compared by `assert_eq!` with
  `Decay::factor`, which is `exp2(-(d/h))`. On this Mac the two differ in the last bit at 0.19% of random arguments; the
  arguments used (0.15, 0.25) agree here, but Windows' library is another. Change all three to `(-(d / HALF_LIFE)).exp2()`
  (`d` = 5.0 and 40.0 in the last two).

## Optional

- `shrink/tests.rs:1091` `the_step_cache_holds_the_last_four_finite_steps`: compares two compiled copies of an `exp2` expression
  exactly, and a NaN by `to_bits` (:1124). Use exact arithmetic (`d * 0.7 + d / 3.0`), and `is_nan()` on both for NaN.
- `shrink/tests.rs:1505` `the_diag_exponent_is...`: says "Each threshold on both sides"; only `d` is. Add `c = 2^256` (want 1),
  `m = 2^699` / `2^700`, and `t = 2^524` / `2^525`.
- `shrink/tests.rs:1493` `a_row_too_light...`: asserts only `> 0`. Want 1e-20 to a relative 1e-12.
- `spec_ext.rs:755` `a_row_whites_test_cannot_take_only_ages`: `[1e77, 0]` ages by the product `x0² = 1e154`; `held(1e77)` is
  true, so the feature's own check is never alone. Add `(vec![1e-5, 0.0], 1e-5, 1e170)` to `aged` (`w x² = 1e160` fails,
  `w x⁴ = w e⁴ = 1e150` hold).
- `refit_agree.rs` `the_band_is_held_after_half_the_passes` and `a_quantile_half_at_a_level...`: rest on the pass counts of
  found rows; watch them on Windows.

Kind 6: 3 (`spec_ext.rs` "with its own square's row fine"; `spec_ext.rs` the arch test's "(e, w)" comment;
`shrink/tests.rs:1521` "2^256 holds", where the code gives 1).

## Kinds 1, 2, 5

- Kind 1: none. Library code outside tests gains only `#[cfg(test)]` counters and `mod` lines.
- Kind 2: none found. Oracles are `crate::oracle`, longhand definitions or exact values.
- Kind 5: the one weak test listed under Optional.

## Checked

Recomputed (over 25, by hand unless said): the arch guard's 7 values and White's kept and aged products (spec_ext); the
Spiegelhalter overflow rows; `is_psd` bounds -1.42e-4 and -1.42e-24; the identity target 10/3 and the k = 70 norm 0.5; fused
sums 6/4, 6/16, 6/1; the subnormal pair 0.5, 1.5; 18 diag exponents; the exponent vector [0, 73, 0] (shrink); covariance under-
and overflow products (refit_agree); packed indices and the capped precision (evidence); decay factors 0.15, 0.25, 2.0 and the 5%
chi-square points for 1 to 4 degrees (by Python).

Every other entry the range adds to the two ledgers was read and held by reasoning, not by a run. The two `failures += 1`
entries (iteration cap) are plausible: I found no input that reaches the cap and did not search for one.

Not read whole: the production code of `warmup.rs`, `identify.rs`, `inflation.rs`, `robust.rs`, `ewcov.rs`; `huber_refit.rs` past
line 620 (parts only); `docs/TESTING.md`'s rules (headings, and the opening of "The math library's last bits", only).
