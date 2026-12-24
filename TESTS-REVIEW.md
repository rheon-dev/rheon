**From the coordinator.** A second reader went through your finished tests (sha 593ebd084). Do the lines marked must, and the optional ones that take a few minutes; leave out any you find wrong, with the reason in the commit message. One commit. These tests are shared with other branches, so change them here only. Then go on with your batch.

# Review g-base: 0ab74ae5b..593ebd084

All paths are under crates/rheon-core/src/ unless given in full.

## 1. Changes outside test modules and test files (no behaviour can move in a non-test build)
- dist_fit/nig.rs:277 `#[cfg(test)] FAR_PANELS_TAKEN.with(|c| c.set(c.get() + 1));`, :358 the thread_local: cfg(test) only. optional
- ewcov.rs:246 thread_local PAR_ROWS_TAKEN, :266 `#[cfg(test)] PAR_ROWS_TAKEN.with(..)`: cfg(test) only. optional
- ewclass.rs:555 thread_local JITTERED, :1730 and :1759 `#[cfg(test)] JITTERED.with(..)`: cfg(test) only. optional
- rcov.rs:1568 thread_local ANY_WIDTH, :1596 `#[cfg(test)] ANY_WIDTH.with(..)`: cfg(test) only. optional
- solve.rs:1006 `#[cfg(test)] SHORT_COLUMNS.with(..)`, :1149 SHORT_COLUMNS, :1287 thread_local NARROW_TAKEN, :1305 `#[cfg(test)] NARROW_TAKEN.with(..)`: cfg(test) only. optional
- Repo root: BRIEF.md, caught-g.txt, strip_tests.py, survivors-g.txt are in the diff at this SHA; the branch's own BRIEF.md says they are not for merging. Delete before the merge. must

## 2. Expected value from the code under test
- clock_kernel/mutant_tests.rs:66 the definition's weight is `window.clock_weight(r)`, the code's own. Write Truncated `r < 0.5` and Trapezoid `min(1, 2(1-r))` in the test. optional
- dist_fit/skewt_fit/mutant_tests.rs:96 threshold read from WALD2_95. Write 5.138380785321452 (scipy brentq, recomputed). optional
- dist_fit/skewt_fit/mutant_tests.rs:181-189 `want` repeats info_lattice's own phase_avg_info call; only the tail closure differs. Say that this is all it checks, or compare with a brute sum of p*g*g'. optional
- cluster/gmm/mutant_tests.rs:219-223,246 the BIC and gains use the code's mean_loglik (and params, pinned at :43). Only the wiring is tested; write the mixture density out. optional
- dist_fit/mutant_tests.rs:36-42 the byte counts follow target_bytes' own decomposition (`33 rounded up to 34` has no source but the code). Hold one family to a measured serialized size, or name the source. optional

## 3. Wrong behaviour pinned as right
- None found. (ewcov/mutant_tests.rs:178 late row at unit weight is right: the bank applies the age factor to the weight before the core sees it, rheon-polars/src/stream.rs:3897.)

## 4. Fragile or slow
- dist_fit/ged/fit/mutant_tests.rs:67-83 a 30 s wall-clock limit around two 4,000-row lattice fits (debug build, loaded machine or Windows). Not measured. Time it, or cut the rows. optional
- solve/mutant_tests.rs:141 the lanes test is x86_64 only, so llt_lanes has no direct test on arm64 (NEON). Add a pulp::aarch64::Neon arm. optional
- No exact equality on a platform libm result found that can differ (decay factors are exp2 of whole numbers or libm; hat scores are libm::log on both sides).

## 5. Weak
- ensemble/mutant_tests.rs:28-33 `f64::MAX / 0.1` is +inf, so w*A and w*B BOTH overflow. The comment says only w*A does, and `a.is_finite() && v.is_finite()` changed to `||` passes. Use `PoolLean{cov: f64::MAX, var: 0.0}` and then `{cov: 0.0, var: f64::MAX}`, each with weight f64::MAX and pools [0,1,0.1,0.9], and assert the sums are unchanged. must
- dist_fit/gamma/mutant_tests.rs:10-20 tolerance 1e-13, but the a^-9 term is 1.6e-15 (the comment says it is above the rounding and tested). Compare with mpmath 0.004166319691996922457 at 3e-17 (5-term series is 9.5e-18 off, 4-term 1.6e-15). must
- cluster/gmm/mutant_tests.rs:123-125 asserts only finite, and the comment says it "keeps its numbers"; the first call moves 4.0 to 3.1875 (3/4*4 + 3/16*1), the second leaves it. Assert 3.1875 after each. must
- normalized_conformal/mutant_tests.rs:157-163 1e-300 * 1e-30 is exactly 0, not a subnormal, so `>= MIN_POSITIVE` cannot be told from `> 0`. Use lam = 1e-10 (product 1e-310). must
- ewcov/mutant_tests.rs:103 the 2^19 threshold is tested at k=8 and 725 only. Add (724, 4, false). optional
- dist_fit/trusted/mutant_tests.rs:67-72 the doc says both converge at the ratio and both refuse below it; only equality of the two is asserted. Add `assert!(!converged(..))` at bound*(1-1e-9). optional
- dist_fit/lattice/mutant_tests.rs:146-149 ll within 100 (ln 1000 = 6.9 could be dropped), gc/gs only finite; known: gc = +-1000.001, gs about 1000001. Tighten to 1e-6 and assert both. optional
- dist_fit/student_t/mutant_tests.rs:80-81 the band es in (1.1t, t) is about 100 times the tail width; true es/t is about 1.0007. Bound at 1.002t. optional
- dist_fit/weibull/mutant_tests.rs:68-72 asserts only None; add a neighbouring cell that returns Some (same ax at shape 100). optional

## 6. Names and comments that do not state the behaviour
Count: 1 beyond those in 5 (dist_fit/skewt_fit/mutant_tests.rs:90 calls 5.138 the chi2_2(0.90) quantile; that is 4.605. 5.138 is the 0.95 quantile of half chi2_1 + half chi2_2. Worth fixing.) must

## Recomputed numeric expectations
With mpmath/scipy/exact rationals: student_t cdf at -8, -2.5, 3 and ppf at 1e-15, 1e-30 (5); C series c1, c3, c5, c7 and the I_eta_eta series against a numerical Fisher information; gamma ln-minus-digamma at 1e-9, 1e-7, 9.9e-7, its derivative at 1, 2, 5, 8, 17, zeta(3), Stirling tail and term sizes; four conformal weighted quantiles (decimal coverage); 5.138 and 4.605.
By hand: gmm parameter counts and row bytes, Kish sizes, kmeans metric 3/8 and 1/200, far radius 8, merge and dead-floor cases, inertia 51, seeded centres, micro metric, ewcov late-row means and mixing factors, hat Hoeffding eps (1.16, 0.73, 0.45) and leaf variances 2 and 8, two-parameter/t byte numbers, 2^-1022 aging, condition slack 74u, pivot 1/0.19, norm estimate 4.

## Not done
Built and ran nothing. All 34 new test files and every source hunk under crates were read. scripts/mutants_equivalent.toml and mutants_tolerated.toml were skimmed with long reasons cut at 260 characters; their claims are NOT verified. survivors-g.txt and caught-g.txt not read. Whether each test kills its mutant was checked only where the assertion looked unable to.
