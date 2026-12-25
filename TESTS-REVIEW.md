**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: faults of the library
are filed as PLAN tasks, leave that code alone. The faults are PLAN 1057 (being fixed) and 1066. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so.
Then delete this file and commit with "Done: Q and AO review" in the message.

# REVIEW-q: batches Q and AO (boundary, ensemble, dist_fit, rcov), `593ebd084..a3b1c9cc1`

`core/` is `crates/rheon-core/src/`. `eq` is `scripts/mutants_equivalent.toml`, `tol` is `scripts/mutants_tolerated.toml`. Nothing was built. "(port)" is a Python port of the code; "(package)" is a run of the installed build in slot 2. The wave is `wave-2026-12-23-4`.

## 1. Production code changed
None that can move behaviour: `#[cfg(test)]` module lines, and `core/ensemble/probe.rs`, which is declared under `#[cfg(test)]`.

## Findings

**A. must. Nine `tol` entries on `positive_lattice_info` (core/dist_fit/lattice.rs) give a size about 50 times too low (tol lines 2299 to 2401, "at most 2.6e-6 of the diagonal apart over exponential and Lomax laws").**
- The function's callers are the lognormal, Weibull and gamma lattices. Over lognormal laws (port) the mutants part by up to 1.4e-4 of the diagonal: mu = -3, s = 1.5, h = 3.
- The original is itself about 7.0e-5 from a long walk there, so the kind `below-error` can stand.
- Change: in each of the nine, "at most 1.4e-4 of the diagonal apart over lognormal laws (mu = -3, s = 1.5, h = 3), where the sum itself is 7e-5 from a walk over every bin". Fault 1 below will move these lines: measure again when it is fixed.

**B. must. Two `eq` entries on `solved_quantile` (core/boundary.rs) are ties, which docs/TESTING.md says are "tolerated, never equivalent" (eq lines about 1004 and 1013).**
- `while fhi < 0.0` (`<` to `<=`), and `if fm.abs() < 1e-11 || (hi - lo).abs() < 1e-9` (`<` to `<=`, both). Their reasons say "a floating-point coincidence".
- Change: move them to `tol` with kind `tie`. In the first, replace "both return `q0 + 1`" by "both return `q0 + 1` to rounding", since one forms `(hi * flo) / flo` and the other `(lo * fhi) / fhi`. Correct the counts in docs/TESTING.md.

**C. must, at the merge. `sup_abs_bm_isf` was changed on the wave by PLAN 1006.**
- `tol`: the entries on `let x0 = (-2.0 * libm::log(0.25 * alpha)).max(1.0).sqrt();` (`delete -`, `*` to `+`, `*` to `/`) lose their line. The wave has `quarter`, `ln_quarter` and `(-2.0 * ln_quarter).max(1.0).sqrt()`. Drop them or rewrite them against the new lines, with the levels measured again.
- `eq`, lines 5134 to 5172, four entries: "At `α <= 1e-323` ... the original hangs in this loop (a fault filed); from 1.5e-323 up the entry holds" is no longer so. Delete that sentence, after checking the claim at 1e-323 and 5e-324 on the fixed code.
- The wave keeps equivalents in `scripts/mutants_equivalent/rheon-core-<module>.toml`. Every other entry's line is still on the wave (checked by script). I did not check whether an `eq` entry is already listed there.

**D. optional. core/rcov/mutant_ao_tests.rs:254, `the_bandwidth_is_the_documented_rule` (kind 2).**
- `rule` and `documented` repeat the code's own arithmetic and call its `parzen_c_star` and `parzen`, so a wrong rule or constant passes.
- Change: add one case by hand. `iv_floor = Some(1.0)`, every `omega2` 0.01, every sparse variance 1, n = 300, most = 40: `3.5134 * 0.1^0.8 * 300^0.6 = 17.06`, so the bandwidth is 18.

**E. optional. core/dist_fit/lognormal/mutant_ao_lattice_tests.rs:257, `a_narrow_law_far_above_its_floor_is_binned` (kind 5).** It stops at a mean of 20 steps, short of fault 1. When that is fixed, add mean 100, sd 1, step 1.

**F. optional. core/boundary/mutant_q_tests.rs:9, `within_a_minute` (kind 4)** fails after 60 s of wall clock. The searches take far less, so only a stalled machine fails it. No change needed.

**G. optional. `tol` on `phase_avg_info` (line 2271)** is measured on normal and Cauchy laws; its callers include skewt, ged, johnsonsu and nig. Say so, or measure one skewed law.

Kinds: 1: 0. 2: 1 (D). 3: 0. 4: 1 (F). 5: 1 (E). 6: 0. List entries: A, B, C, G.

## Other entries tried and holding
- `student_t.rs` `cdf`, `d2` and `d3`: claimed over |z| up to 38. Past it Newton's `x` does part (at eta 9.99e-6, z = -1000: -506 against -2989), but every CDF there is 0 or 1 (port).
- `student_t.rs` `ppf`, `||` to `&&`: `beta_inc_inv` is NaN outside [0, 1].
- `trusted.rs` `box_step`: `solve` refuses a result that is not finite.
- Boundary's loops never entered, boosting's and bagging's weights and draws, rcov's `bandwidth`: no input found that parts them.

## Library faults

**1. Major. `positive_lattice_info` reads only the first 81 bins above `floc`.** PLAN 1057 has "5 to 10% off in its shape entry"; this is orders of magnitude. Fold it in and raise it before 2.3.0.
- Past bin 80 the whole law falls into one wide bin, scored at its geometric middle. Standardised `[I_mu s², I_ms s, I_ss]` for a lognormal (port):

| mean, sd, step | code | bins summed |
| --- | --- | --- |
| 100, 1, 1 | 1105, 36,691, 1.218e6 | 0.923, 0.0026, 1.710 |
| 85, 3, 1 | 185, 2574, 35,913 | 0.991, 0.0013, 1.963 |
| 70, 1, 1 | right | |

- (package) `dist_fit` with a `resolution`, `half_life` 200, 4,000 normal rows rounded to the step, the level up 3 sd at row 2,000. At mean 50, sd 1, step 1 all three families follow it. At mean 100, lognormal and gamma never serve (`not_converged`), and **weibull goes on serving the old fit**: median 100.147 at rows 1999, 2400 and 3999, where the level is 103, with no reason given.
- Suggested fix: start at the mode's bin and walk both ways, as `phase_avg_info` does.

**2. Minor, not in PLAN. `student_t::cdf` is NaN at a finite, legal z.** Below eta = 1e-5, `expand` takes `x^7`, which overflows: z = -1e46 at eta 1e-6 is NaN, where the CDF is 0 (port). Values up to 1e100 are legal. Return 0 or 1 once |z| is past 40 or so.

**3. Minor, not in PLAN. `NormalLattice::info` past about 1e16 steps from 0** gives `[4, 0, 9]` or `[0, 0, 1]` for `[0.92, 0, 1.71]`. The branch's own input-bound entry records it.

## Read and recomputed
- Read in full: every test file the range adds in boundary, ensemble, dist_fit and rcov, and every list entry it adds. Code read: the parts of boundary.rs, ensemble, lattice.rs, lognormal.rs, student_t.rs, skew_t.rs, trusted.rs and rcov.rs that the tests and entries touch.
- Recomputed by hand: the pool's lean 0.2 and 0.02; detector means 13.5, 9, 14; the four BOLE orders; pending clocks 14, 7, 5; the 100 to 170 band of the draw count; boosting's vote weights and caps; `trusted`'s step, statistic and free patterns; the bandwidth in D. By port: the lattice information over lognormal laws, and `student_t`'s `cdf`.

## Not read
The rest of those source files. Config literals were compared with the wave by field name only (none of those the tests build has changed), not compiled.
