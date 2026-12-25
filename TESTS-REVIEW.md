**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: faults of the library
are filed as PLAN tasks, leave that code alone. A mutant that is only slow is caught by a first-line check, as the reading says, not listed as endless. The low far tail is PLAN 1052. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so.
Then delete this file and commit with "Done: BI review" in the message.

# REVIEW-r2: a9d58f34e..01d5fb4db (vm/survivors-r), batch BI, dist_fit/nig.rs

Batch AK was read in REVIEW-r.md (its range ends at a9d58f34e), so this is batch BI alone. `def` is crates/rheon-core/src/dist_fit/nig/definition_tests.rs, `tol:N` is scripts/mutants_tolerated.toml line N at 01d5fb4db. No Rust was built or run; numbers are from Python ports.

## 1. Production code
Only `#[cfg(test)] mod definition_tests;`. Nothing can move.

## 2 to 6. Tests
All seven tests read whole. None pins a wrong behaviour, none is a copy of the code, none is fragile. Checked by port: the first multiple of pi with exp(ln z) = z is pi itself, and `a % pi` is exactly 0 there; the tail at 5.7 reads 5.225e-69 for 7.436e-69 (0.703, inside the factor of two); the last test's row by hand (log density -1.2e308, scores finite, the skew's score in phi 2.4e308).
- def:42-46 `a_tail_past_the_usual_cut...` records a known fault (PLAN 1052) with a bound that still passes once it is mended. When 1052 is done, tighten the factor of two to 1e-9 relative. optional
- def:113 `f + s = 1` holds by construction (one is 1 minus the other). The slope and the positivity do the work. optional

## 7. The tolerated list: 36 entries (38 mutants), all judged

**must: 18 entries of kind `loop` are not endless.** Each says so itself ("runs its 200 steps", "to their caps"). `ppf_tau` stops at STEPS = 200 and `Grid::far` at FAR_PANELS = 1,000, and `bessel_k01e` returns NaN at once for an argument below 0. They are only slow, and tests do fail on them. They are:
- `shape` with a = -1 and zeta = 1: tol:1922, 1932, 1969, 1979, 1989, 2026, 2036, 2046;
- `Grid::w`: tol:2056 (columns 73 and 78), tol:2067;
- `Grid::integral`: tol:2088, 2097, 2106, 2115, 2124, 2134, 2143, 2152.

What to do: make the tests that draw thousands of quantiles fail at their first line. Add one helper in dist_fit/tests.rs and call it first in every test that feeds `nig::ppf` draws (tests.rs:535, 564, 594, 609, 620; tests/infinite.rs `the_heavy_tailed_log_scores_far_out_are_numbers`; tests/positive.rs:426; mutant_tests.rs:232; state_tests.rs:125; fit4/tests.rs:451, 470, 495):

    let th = nig_theta(1.5, 0.5, 1.0, 2.0);
    assert!((nig::cdf(0.3, &th) - CDF).abs() < 1e-9);
    assert!((nig::ppf(0.2, &th) - PPF).abs() < 1e-9);

with CDF and PPF the mpmath values at the end of this file (30 digits, the density integrated in asinh). Use constants, not `cdf(ppf(p)) = p`: a wrong integral agrees with itself. Then delete the 18 entries and run those 20 mutants again. If one still times out, keep it with a reason that says "slow, not endless", and add that meaning to the kind in the list's head and in docs/TESTING.md.

**must: tol:2078 `Grid::node`, `/` to `*`, is false at the edge of the doubles.** The constant cancels only while the sums are finite, and the mutant's are pi^2 = 9.87 times larger. The location entry is a mean of (d/s)^2. Port at tau0 = 0: at zeta = 2 the crate's information is finite and the mutant's infinite, so `info` is None, at a scale of 5e-154, 3e-154 and 2e-154 (a standard deviation of 1.4e-154 to 3.5e-154, a legal column); at zeta = 1e4 at a scale of 1e-151. Either say in the reason "except where the information itself is within a factor of 10 of the largest double", or catch it with
`assert!(NigFree::info(&[0.0, 1.4142135623730951e-154_f64.ln(), 0.0, 2.0_f64.ln()]).is_some())` (`libm::log` in that file's style). In ordinary range my port gives 3.0e-15 over 300 shapes, as the entry says.

The other 17 `shape` entries (zeta = 0) are endless as said: the half-width is infinite, the panel count `inf as usize`. Every `columns` value matches its line, and no entry covers a mutant other than those it means.

## 8. Faults of the library
- `cdf_sf` low past the usual cut: known, PLAN 1052.
- None new.

## 9. Joining with wave-2026-12-23-4 (e5bbd342f)
Conflicts: docs/TESTING.md and scripts/mutants_tolerated.toml, both by position: keep both sides, count again. nig.rs merges cleanly.

## Not checked
Kill claims (nothing was mutated). The commit says quick.sh --extended was still running at the last commit.

## Constants for section 7
norminvgauss(a = 1.5, b = 0.5, loc = 1, scale = 2), mpmath: CDF at 0.3 = 0.18420177418360170391; PPF at 0.2 = 0.3806602166872537192.
