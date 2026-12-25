**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: the faults of the library
are filed as PLAN 1070, leave that code alone. Inputs were derived by reading and ports: where the crate differs, trust the crate and say so.
Then delete this file, and any brief, list and `strip_tests.py` still on the branch, and commit with "Done: BM review" in the message.

# Review g, batch BM (qp.rs, second half): 0def756f0..a2330b493 (read by git, nothing built)

`sub` is `crates/rheon-core/src/qp_second_subproblem_tests.rs`, `lin` is `qp_second_linalg_tests.rs`, `tol` is `scripts/mutants_tolerated.toml`
(on the wave: `scripts/mutants_tolerated/rheon-core-qp.toml`). "(port)" is a Python or C port of the code's lines.

## 1. Production code changed
Only `#[cfg(test)] mod` lines at the end of qp.rs.

## Must

**A. `tol`, `solve_subproblem_psd`, `let curved = |j: &usize| evals[*j] > eig_tol;`, `>` to `>=` (kind tie): the reason is false, and the result is not
the same.** The limit is reached to the bit: `diag(1, 1e-12, 0)`, and the module's own `an_eigenvalue_at_the_rounding_of_the_largest_is_flat`
stands on it (`2 * 5e-13 == 1e-12 * 1.0`). There the mutant calls the direction curved, the pseudoinverse below still skips it
(`evals[j] > eig_tol`), and so its slope is lost: neither a ray nor a step (port).
Change: delete the entry and add a test beside `an_eigenvalue_...`:
`At { h: diag(1, 1e-12, 0), c: [0, 1, 0], a: [1; 3], y: [0; 3], state: all Free }`, `step(false, 0.0, false, GRAD_TOL)`; assert
`Step::Took { mu: 0.0, direct: false, ray: Some(true) }` and `w.p == [0.0, 1.0, 0.0]`. The mutant gives `ray: None` and `p = 0`.

**B. `tol`, `solve_subproblem_psd`, `null_norm2 += coeff * coeff;`, `*` to `/` (kind below-error): the difference is not below any error.**
On `solve_qp` with H = [0], c = [1e-170], the box [-1, 2], started at 0, the minimum is x = 2. The mutant takes the ray and gets there; the code
takes none, never moves, and answers `Failed` (by trace of the code). The mutant is the right one and the code has the fault (library fault 1).
Change: take the entry out of the tolerated list. Either fix the code (`Some(ray)` where any direction was kept, a flag set beside `d_null`, in place
of `null_norm2 > 0.0`; then the line and the mutant go) or let the mutant wait for the PLAN task that names fault 1.

## Optional

**C. `tol`, `min_eig < -1e-6 * max_eig.max(1.0)`, `<` to `<=` (tie).** That either side is as good holds, but the tie is easily reached, by
`diag(1, -1e-6)`, and TESTING.md's kind is "one no input can be built to reach". Either add `(-1e-6, false)` to the list in
`a_block_curving_downward_is_refused_past_its_rounding` and delete the entry (exact at both tops, 1 and 4), or say in the reason that `diag(1, -1e-6)`
reaches it.

**D. `tol`, `let helped = left.abs() <= 0.5 * last;`, `*` to `+` (loop).** It is a true endless loop, but only on subnormal numbers: over 3.7 million
random blocks at ordinary sizes, pivots down to 1e-13, no residual ever stalled above its rounding, and `!helped` was never what ended the
refinement (port). With the right-hand sides near 1e-310, where `4 (d + 2) eps * size` is 0, 40% stall for ever, and at 1e-300 2%. Say so:
"where the terms are under about 1e-300 their rounding limit underflows, a residual of a few 5e-324 stalls above it, and is corrected for ever".

**E. `tol`, `jacobi_eigh`, the scan from the diagonal (below-error): "eigenvectors turn only among eigenvalues that close" is imprecise.** An entry of
1e-15 of the largest turns a vector by `1e-15 max / gap`, 1e-3 where the gap is 1e-12 of the largest. That is the error the code leaves by not
rotating it. Say that instead.

## Other kinds
- 2: none. The oracle is faer's LU and eigensolver, or a hand value; `At::work` calls `recompute_grad` to set up the state only.
- 3: none.
- 4: none. No `ln`, `exp` or `powf`; the exact equalities are on sums, products and square roots.
- 5: none. 6: none.

## The entries that hold
- `equivalent`, the four of `tau.abs() > 1e150`: a rotated entry is above 1e-16 of the scale, and the scale is at least 1e-300, so `|tau|` is under
  `n 1e16`; an infinite or NaN entry never reaches the line with a finite scale. H is finite by `solve_qp`'s own check.
- `mu += more`: the correction is `eps |a||v| / aw`, always the rounding of the gradient's terms. `size += t.abs()` and `|| -> &&`: a residual of
  exactly 0 repeats for ever, yes. `cholesky_strict` from the diagonal: `s / sqrt(s)`, and `inv` is formed before it.
- `slope > STEEP * ...`: only the ray's `clear` flag turns.

## Library faults
1. **`solve_subproblem_psd` takes no ray where the slope is under 1.5e-162**, since its square is 0. Input in B. The session saw it too (commit
   90b0e4b8c: H = diag(1, 0), c = (1e-170, 1e-170) answers `MaxIter`, at 1e-150 `Failed`). NOT in PLAN: 1014 is another cause of `MaxIter`, 1045 is about
   uneven scale. No model was found that hands `solve_qp` such a slope. XS.

## Recomputed
The slope limits 0.0566 and 5.66 at C = 1e9, 5.66e-8 and 5.66e-6 at 1e3; the reflection's 4.44e-6; the leak's share 8.88e-5; the six
eigenvalue cases, three of them exact ties; the pivots 1e-6 and 1e-8 beside 1e6 (limit 1e-7); the four downward curvatures; the big solution's
y0 = -1e8; the one-coordinate step; the reflection's four images; `s / sqrt(s)`.
Read whole: both new test files, qp.rs from `solve_qp` on, `solve_ridge_qp`. Not read: caught-bm.txt; that each caught mutant is caught was not checked.
