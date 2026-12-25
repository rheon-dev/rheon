**From the coordinator.** Correct the "must" points about tests and lists; the rest is optional. The points under "Product faults" are the
library's: leave that code alone (filed as PLAN 1053 and 1054). Inputs were derived by a port in Python: where the crate differs, trust the
crate and say so. Then delete this file and commit with "Done: BC review" in the message.

# Review of batch BC on branch v, d449ed750..3a35cc09f

Production code: `#[cfg(test)] mod` lines in `garch.rs`, and in `garch/linalg.rs` a `#[cfg(test)]` thread-local
`KKT_SOLVES` with its count in `kkt`. No release behaviour can move. No test pins a wrong value as right.

"By a port" below means a Python copy of the Rust in doubles (`v2/kkt.py`, `v2/reach.py`, `v2/dep.py`); no Rust was run.

## Product faults: `HalfSpaces::project_exact` / `kkt` (garch/linalg.rs, about 459-530)

1. must (to the coordinator, not this batch's fixer): **the known fault is real, and a model can reach it, though not on
   returns of an ordinary size.** Rows `x0 >= 0, x1 >= -5e-4, -x1 >= 4e-4`, identity metric, from (-1e9, 0): the port also
   gives (0, -5e-4), the minimizer being (0, -4e-4).
   - Cause: a multiplier is excused down to `-1e-12` of the *largest*, and multipliers carry units, one over their row's.
     `garch`'s ω row has a multiplier of order 1/variance, and an input's `π` row of order input/variance.
   - Reach, by the port, on GARCH's set, standard errors 0.05 v, 0.01, 0.02 in (ω, α, β), random correlations. The exact
     solve alone, 4,000 draws at each v: no wrong answer at v = 1e-2 to 1e-10; at v = 1e-12 and 1e-14 up to 50 standard
     errors off (β = 0 for 0.9999). Through `project_metric`, 250 draws each, where the exact solve runs only when
     Dykstra's sweeps miss their stop (7 of 250, or 18 with an input): 3 wrong at v = 1e-14, and 1 wrong at v = 1e-4 with
     an input of size 1e9 (a traded volume). None at v = 1e-4 to 1e-12 without an input, or with inputs of 1e4 to 1e8.
     The metrics are random draws, not ones a stream gave: no stream was run.
   - Effect: a fit's ascent only tries the point (`optim.rs:150`); a row's step takes it (`series.rs:759`).
   - Fix: judge each multiplier on its own terms. With `G = (A_S M^-1 A_S')^-1`, `lambda_c = sum_d G_cd (b_d - a_d x)`, so
     refuse where `lambda_c < -1e-12 * sum_d |G_cd| (|b_d| + sum_k |a_dk x_k|)`. `G` is the multiplier block of the KKT
     inverse: solve the same matrix for `e_(n+d)`, only when some multiplier is negative. Dividing by the row's length
     alone is not enough: v's example has unit rows and an identity metric.
2. must (to the coordinator, **new**): **a set of linearly dependent rows can be returned as the answer, with a point
   outside the set.** `alpha >= 0`, `beta >= 0`, `alpha + beta <= 1 - 1e-4` cannot all be active, so their KKT matrix is
   singular; but `lu_solve` refuses only a pivot of exactly 0, and rounding leaves one near 1e-17. The multipliers come out
   near +1e17, all positive, and `inside` skips the rows in `s` (`.filter(|i| !s.contains(i))`), so nothing sees that
   the point misses its own active rows.
   - By the port, GARCH with one input at v = 1 and input size 1, x drawn near the corner: 221 of 6,000 exact solves return
     a point outside the set, by up to about 1 in α + β, or with ω near -2; for 45 of them Dykstra had not stopped, so `project_metric`
     returns it. `v2/dep.out` holds one such input in full. The callers then take its Euclidean projection: inside the
     set, but not the minimizer.
   - Fix: in `kkt`, check the rows of `s` too, `|slack| <= 1e-12 * size`, and return `None` otherwise.
   - Fixes 1 and 2 together, against the least objective over all sets in unit coordinates, 1,500 draws with v from 1e-16
     to 1 and inputs from 1 to 1e10: 0 wrong and 15 with no answer; fix 1 alone 8 wrong; the current code 129 wrong. So
     the 15 need a fallback: where no set passes, take the least objective among the sets that pass fix 2 and today's
     multiplier rule.

## Lists

- must: `mutants_tolerated.toml`, `HalfSpaces::kkt`, `*l < -1e-12 * top`, `<` -> `<=`, kind "tie". An input reaches the
  tie, and the answers differ: rows `x0 >= 0, x1 >= -1e-3, -x1 >= 4e-4`, identity metric, from (-1e9, 0). The multiplier is
  -1e-3 and `-1e-12 * 1e9` is -0.001 to the bit: the code returns (0, -1e-3), the mutant (0, -4e-4), which is the
  minimizer. Fix 1 rewrites the line, so delete the entry with it. Until then, replace the reason with this input and
  say that the mutant's answer is the right one; do not add a test that pins the code's.
- must: `mutants_equivalent.toml`, `gramfit/cd.rs` `warming_up`, `dof > k` -> `>=`. "No stream found brings `dof = 0`" is
  not a reason for equivalence, and a direct call tells them apart: `warming_up(Some(1.0), 0, true, 0.0, (10, 1e-6))` is
  true (edge 0, need 0.69), the mutant's false (NaN < need). Delete the entry and add that call as an assertion in
  `gramfit/mutant_tests.rs`, beside line 59.
- The rest stand. Every column given in the garch/dist.rs entries points at the operator its reason describes; `r^2`,
  `n2 r^2` and `n2 r + r` are under half an ulp of 1 or of 704 for every `nu` in [2.05, 300]. `pivots_clear`'s two,
  `project_exact`'s `+` -> `*`, the two endless loops, `face_basis` and `dykstra` hold by reading. The 1.3e-10 in the
  `face_basis` entry was not recomputed.

## Tests

- must: clippy's `excessive_precision` (`-D warnings`) will refuse 18 literals in `garch/dist_oracle_tests.rs`, by its rule
  as I know it (not run). Write each as the shortest form of the same double:
  0.31168831168831169 -> 0.3116883116883117; 0.44596915881565817 -> 0.4459691588156582;
  0.072467033424113218 -> 0.07246703342411322; 0.0050505050505050505 -> 0.00505050505050505;
  0.87305122494432071 -> 0.8730512249443207; 3.8056802088626171 -> 3.805680208862617;
  355.36735608074375 -> 355.3673560807438; 366.93229223393438 -> 366.9322922339344;
  0.96594436409888063 -> 0.9659443640988806; 0.25195055159128188 -> 0.2519505515912819;
  0.0081935901470117236 -> 0.008193590147011723; 4.3876293564820721 -> 4.387629356482072;
  0.64200920491051189 -> 0.6420092049105119; 0.80919551924455474 -> 0.8091955192445548;
  0.86558213189790119 -> 0.8655821318979012; 0.20006605678347961 -> 0.2000660567834796;
  353.10363931410291 -> 353.1036393141029; 0.84137494864921403 -> 0.841374948649214.
- optional: `linalg_oracle_tests.rs`, `a_set_holds_a_point_to_its_tolerance_of_each_constraints_size`: the comment says the
  size is `3 + 4 + 3`; at (7, 2) it is `7 + 4 + 3 = 14`. The assertions are right.
- Weak: none that matters. Fragile: none found; garch's `exp` and `ln` are the `libm` crate's, so the bit equality in
  `a_long_sum_is_the_variances_exact_sum_to_a_rounding` holds on every platform.
- Names and comments that do not state the behaviour: 1 (the size above).

## Values recomputed (mpmath, 40 to 60 digits)

All 13 rows of the density table, 4 values each (within 1.4e-15 relative); all 15 Fisher entries by quadrature of the score
products; EGARCH's 8 values with `M` by quadrature; bocpd's 2; `ln_gamma_q(7.6875, 2.9375)`; the beta row at the double 0.9.
All right.

## Not done

Nothing built or run in Rust. Not recomputed: root's 27-evaluation row (its input is REVIEW-v's), and the random
matrices of `linalg_oracle_tests.rs`, which were read.
