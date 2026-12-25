# Review p, batch AU: 2645214e1..refs/hand/p (dynamic_factor/start.rs, 756 mutants)

Nothing built or run in Rust. Read whole: start.rs, start/mutant_tests.rs, lin.rs, em.rs and filter.rs up to the calls used, the three list
entries, the eight tolerated ones, TESTING.md's change. Checks are a numpy port of `fit` and `pca_start` (p-au/*.py), each basis mutant in it.
T = crates/rheon-core/src/dynamic_factor/start/mutant_tests.rs. L = scripts/mutants_tolerated/rheon-core-dynamic_factor.toml.

## Must
- L, `replace == with !=` (`+ if i == j`), and `replace + with *` at column 81 | wrong entry: an input tells them apart, and not by a small amount.
  At r = 1 these bases are `cos + 1` off the first series and `[2, 1, 1, …]`. Both are orthogonal to sign vectors: (+,-,+) and (+,-,-) at n = 3.
  Those are the leading component of equally loaded series, some with the sign turned. The iteration starts inside another eigenspace, stops at
  round 1 and returns it. On `y_i = s_i (h1 + 0.25 h_{1+i})` the start's loadings are (0.20, 0.10, 0.10) and (0.16, 0.19, 0.03), where the
  original's are ±1.01: `Λ Λᵀ` is off by its own size, not 2.7e-8. EM recovers in the 12 such fits I ran (log likelihood within 4e-7 of itself,
  5 to 8 iterations more), so the harm is to `pca_start`, whose doc promises the principal components. Of the 126 sign patterns at n = 2 to 7 the
  original finds all, column 81's mutant misses 20, `!=` misses 4, every other mutant none. |
  Take both off the list and add a test: for n in 2..=7, each s in {±1}ⁿ with s_0 = 1, 16 rows of `s_i (H[1] + 0.25 H[2 + i])` (Hadamard columns), every
  row a break, r = 1; hold `Λ Λᵀ` to `s_i s_j (1 + 0.0625 / n)` within 1e-6. (White factors: `Λ Λᵀ` = var · eigenvalue / n · s sᵀ, var = 1.0625,
  eigenvalue `1 + (n - 1) / 1.0625`.)
- L, `replace * with +` at column 69 and `replace + with -` at column 62 | wrong entry: by the port, the batch's own
  `series_apart_from_the_factors_carry_no_loading` (T:983) fails both. Column 69: `cos(π(i + 0.5) + x)` alternates in sign at one size, so it is
  orthogonal to an equally loaded pair (n = 4 and 6). Column 62: `cos(π(i - 0.5)/n)` over series 2.. cancels (n = 4: ±0.383; n = 5: 0.588, 0, -0.588).
  The loadings go to series 0 and 1 (0.8 to 1.0 where the test wants under 1e-12). The commit that lists them proved only three mutants by hand
  against that test. | Make both by hand, see the test fail, and take them off the list.
- L, the measured size on every basis entry | too small: "`Λ Λᵀ` within 2.7e-8, log likelihood within 4.8e-11" is of three panels. On 16 ordinary
  panels (6 series, 100 rows) I get 1e-7 with two true factors and two fitted, and 9e-7 with one true factor and two fitted (the second root close
  to the third, 190 to 214 rounds); log likelihood 2.6e-10 over 3 of them. It is still under EM's 1e-6 and no verdict changed. It is measured on what is
  identified. "The same leading subspace" also holds only where the start is not orthogonal to it, true of the original as well. |
  For the seven basis mutants left write: "`Λ Λᵀ` within 1e-6 relative and the log likelihood within 3e-10 where the r-th root is close to the
  next; orthogonal to the leading components only on inputs built for it, as the original's basis is".

After these: `* with +` columns [50], `+ with -` columns [81], `+ with *` columns [62], no `==` entry; TESTING.md 852 mutants in 815 entries.

## Optional
- L, `+=` to `-=` | right, but no size given. The code gives the whole of `Λ` with its sign turned after an odd number of rounds, all else equal to the bit
  (Gram-Schmidt of -X is - that of X). Say that in place of "a column's sign".
- T:1046 `the_same_rows_give_the_same_start` | weak: calls one pure function twice; no mutant of the basis can fail it, and it does not
  support the tolerated entries. Drop it, or keep it as a statement and claim nothing from it.
- T:1026 | "a few dozen rounds": it is 8 and 13. The bound (2..200) holds either way.
- T:829 | "With P = -Q": the matrix is -1e9 I.
- T:677 with T:757, T:938 | each row's density is formed twice, an eigendecomposition up to 225 x 225; keep the running value and subtract. The session
  measured the module at 22 s against 9 s in the mutants profile.
- Kind 6: the two comments above.

## Checked and fine
- Production: `SUBSPACE_ROUNDS` and its one line are under cfg(test), as other modules' counters; `mod mutant_tests;`. Nothing else.
- Equivalent, all three right. `ksum >= 0`: weights are not below 0, so 0 means all 0 and `ksq` 0; column 15 is the `>`. `stat >= 0`: `chi2_sf` returns 1
  at `x <= 0`, the level is at most 0.0005. `wsum >= 0`: 0 leaves `sxx` all 0 and `chol` refuses a pivot not above 0; with no row, the same.
- The three basis columns [50, 69], [62, 81], [88] are the operators named. Every basis is of full rank for r < n to n = 40, all r.
- Full rank is the right shape condition: `factors >= n_targets` is refused.
- Recomputed (port or by hand), 40-odd: the ten Kish and row counts; tries at 4 and 8; 1e-162 squared is 0; the moments (means 3 + 1e9 and 4); the
  seven spans; the eight holds before EM; the component test's three cases (error at most 0.7% of the tolerance; roots' gap 3.6 to 4.8 against the 1.2 asked);
  the zero loadings (1e-14 against 1e-12); rounds; the dof floor's fit (38.6).
- The level test: accepted at its first length in all three cases, last tries 1965, 461 and 37, nearest level 1.2e-4 relative away, EM's stop
  1% or more from its bound: no platform's last bit decides one.
- `least` compared exactly at T:902: the test's products equal the code's (all factors 0.999 or 1), no platform function but `cos`.
- Expected values are independent: faer's eigensolver and LU, one joint Gaussian, definitions. `check_level` takes `null_loglik` and `chi2_sf` from the
  crate, each held elsewhere. The new `tries <= 12` in tests.rs: 1,500 rows allow 9 or so.
- No test pins a wrong behaviour.

## What to do (the coordinator)

Do this first, before going on with batch CN: the three musts, and the optional points that take minutes. Prove each new claim by the
mutation made by hand. The scripts the review names stay with the coordinator; its text holds what you need. Then delete this file,
push with "Done: AU review" in the message, and go on with CN.
