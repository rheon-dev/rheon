**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: faults of the library
are filed as PLAN tasks, leave that code alone. The two garch faults are PLAN 1064 and 1065. Inputs were derived by reading and a port: where the crate differs, trust the crate and say so.
Then delete this file and commit with "Done: AJ review" in the message.

# REVIEW-o2: df81a2f55..08b6d9786 (vm/survivors-o), batch AJ, garch/fit.rs

`fit` is crates/rheon-core/src/garch/fit.rs, `t_o` is garch/fit_tests_o.rs, `eq:N` and `tol:N` are scripts/mutants_equivalent.toml and mutants_tolerated.toml, lines at 08b6d9786. No Rust was built or run; numbers are from Python ports (o2/kent.py, o2/egarch.py).

## 0. REVIEW-o.md's corrections
None is in. It had six, all optional; the range changes no crate file but `t_o`, and the wave holds those tests as they were too (mutant_tests_o.rs is there as sweep_o_tests.rs, unchanged). optional

## 1. Production code
No line changed.

## 2 to 6. Tests
All new tests read whole. None pins a wrong behaviour.
- t_o:1184 `a_starts_statistic_and_gate_are_its_own_informations`: `se_ok` and `collinear` are expected from `params_se_identified` and `collinear` themselves, so it holds only that the fit passes them its own information. The gate has its own test (t_o:740), so this is enough; say so in the comment. optional
- t_o:1054 `collinearity_reads_each_parameter_in_its_own_unit` tries units 1e6 apart only, and the statement fails further out: section 8. must, with the fault
- t_o:1089 makes 66 FIGARCH fits of up to 6,000 rows, and the module's tests took 52 s on the session's machine. Not timed per test. If it is most of that, drop the units 1e3 and 1e-3 for the 2,500- and 6,000-row cases. optional

## 7a. The equivalent list: 32 entries added, all judged
False:
- **eq:6035 `student_t_expected_info`, `>` to `>=` on `if !(s > 0.0`. must.** "At s = 0 the sensitivity is not finite" is wrong: `Filter::predict` divides by `s` only `if s > 0.0`, so at 0 the slopes stay finite and the mutant returns an information where the crate returns None. Delete the entry and add
  `assert!(student_t_expected_info(GarchVol::Garch, 3, 0, &[[1.0, 1.0]], &[], 1.0, &[0.0, 0.0, 0.0, 6.0]).is_none());`
  (A fit's own point has omega at its floor or above, so no stream reaches it.)
- **eq:6077 `params_se_identified`, `||` to `&&` on `if !fb.is_finite() || fb <= 0.0`. must.** It has no `columns`, so it covers three operators on each of two lines (fit:1099 and 1114). The third, column 67, is not equivalent: `!se_fb.is_finite() && se_fb > fb_cut * fb` lets a finite error past the cut through. The gate test (t_o:740) catches it, but the entry would hide it if that test were lost. Add `columns = [32, 45]`; the reason then holds.
Right, reason incomplete:
- eq:6000 `figarch_likelihood_eval`, `&&` to `||`: an `h` below 0 and finite passes the mutant too, and is refused at the end because its logarithm is NaN. Say so. Also eq:5993's "h is never below omega/(1 - beta)" is false by rounding (section 8); its second half carries it. optional
- eq:5965 `kent_satterthwaite_scale`, `tr1 >= 0`: true in exact arithmetic; a trace that cancels to exactly 0 by rounding would part them. I found no such input. optional
- eq:6119 `constant_variance`, `*` to `+`: "never more" is exact arithmetic; computed, the two decrements can part in the last bits at the cut. optional
The other 27 hold by reading, with weights to 1e-100 and 1e100, infinite sums and values below 0 tried on each.

## 7b. The tolerated list: 9 entries added, all judged
- **tol:1821 `kent_satterthwaite_scale`, `*` to `/` in `let d`: false. must.** Measured at a weight scale near 1 only. `d` becomes `h / scale`, which underflows or overflows, and the function then returns its floor of 1. Port, 800 rows of a GARCH with t(5) noise: at weights 1e-100 and returns times 1e30, the crate gives 1.95960 and the mutant 1; the same at weights 1e100 and returns times 1e-35. The likelihood-ratio statistic is then divided by the kurtosis factor alone, so the correction for the tested parameters is lost.
- **tol:1829 `kent_satterthwaite_scale`, `/` to `*` in `let inv_d`: false. must.** Measured in ordinary units only. The scaled entry becomes `h^2`, 1/v^4 for omega. Port, unit weights: 1.95960 against 1 at returns times 1e40, 1e42, 1e50, 1e-42 and 1e-50, all of which the start reads as they are (`unit_for` steps in only where v^2 or 1/v^2 is no normal number).
  Delete both, and catch them in t_o:132 `a_power_of_two_weight_leaves_the_scale_to_the_bit`, or a test beside it. The crate's `d` and `h * scale` are exact there, so the bits must agree: take `h` with coordinate 0 in units of 1e-70 (row and column 0 times 1e-70, in `j` too), and compare `kent(h, j, 4, 1, 1.0)` with `kent(h * 2^-332, j, 4, 1, 2^332)` to the bit, which fails the first. For the second, put coordinate 0 of both in units of 2^-332 and compare with the unit-free call, to the bit or to 1e-12; the mutant's entry underflows and gives 1. Assert the plain value is above 1.
- **tol:1895 `fit`, `delete -` in EGARCH's grid `[-0.1, 0.0]`: false. must.** "The same optimum" was measured at 800 rows. The default start's first try is at 64 rows, where the likelihood has several optima. Port with L-BFGS-B in place of the crate's Newton, from each grid's best point, 200 samples a size: another optimum in 7 at 64 rows, 7 at 128, 6 at 300 and none at 800. At 128 rows, one sample gives (omega, alpha, gamma, beta) = (-0.0037, 0, -0.2134, 0.9527) with a likelihood ratio of 23.4 against (0.0096, 0.1546, -0.4136, 0.7581) with 21.3; another moves gamma from -0.147 to 0.083. Delete the entry. Catch it with a sample of 64 to 128 rows simulated at gamma = -0.3: search seeds in Rust for one where the two grids part and the crate's is the higher, and assert that `got.lr` is at least the statistic at that higher optimum less 1e-6, the optimum found by `maximize` from a fine grid of starts.
- The six ties (`se_om`, `se_fb` twice, `se_p`, `se_b`, `se_lam` at the cut to the bit) hold as ties for a fitted stream. A direct call with a made-up diagonal information may well reach equality. optional
Counts: 665 equivalents, and 186 in 181, match what the range adds (32, 9).

## 8. Faults of the library (neither is in PLAN.md of the wave, by search)
- **`collinear` (fit:1182) forms `(d[i] * d[j]).sqrt()`, whose product leaves the doubles where `d` does not.** Its doc says the units of the returns decide nothing. Omega's entry goes as w/v^2, so the product goes as w^2/v^4. Port, GARCH(1,1) with one uniform input that is plainly not collinear, 800 rows: false at returns times 1, 1e30 and 1e41; **true** at times 1e50, 1e-39 and 1e-50; at weights 1e-100, true at times 1e18; at weights 1e100, true at times 1e-15. The start is then withheld as `not_identified` at every try, for good. `d[i].sqrt() * d[j].sqrt()` mends it (it may move the last bit of a pivot, not a decision in ordinary range). Test: `!collinear(&[1.0, 0.0, 0.0, 1e-200], 2, 2)`. must (file it)
- **The FIGARCH start's likelihood (fit, `figarch_likelihood_eval`) reads a weight lambda_j that rounding leaves below 0 as it is; `Filter::predict` and `variance` read it as 0** (the filter's module doc says why). At phi = 0.1, d = 0.2, beta = 0.1 + 0.2, on the face beta = phi + d, lambda_1 = -2.8e-17. After a return of 1e10 (at weight 1e-20, say, among returns of 1) the next `h` is about -2,775, so the point is refused in the fit though the filter accepts it. Rare. `lam.max(0.0)` in the variance alone mends it. optional (file it)

## 9. Joining with wave-2026-12-23-4 (e5bbd342f)
- scripts/mutants_equivalent.toml is deleted there: move this range's entries (31 after the deletion) to scripts/mutants_equivalent/rheon-core-garch.toml. must
- mutants_tolerated.toml and docs/TESTING.md conflict by position; keep both sides, count again. fit.rs is the same on both. must
- Not for merging: BRIEF.md, strip_tests.py, caught-aj.txt, caught-o.txt, survivors-aj.txt, survivors-o.txt.

## Recomputed
Quantiles 0.9, 0.975, 0.99 and chi2 0.999 against scipy, and the five adaptive cuts; the start grid's units and moved points (13 numbers); the trace ratio 9; the metric projection (0.8, 0.2); the margin, floor and overflow cases of the gate (by hand). 26 or so in all.

## Not checked
Kill claims (nothing was mutated). caught-aj.txt mixes caught and listed mutants, so it does not tell them apart. optim.rs, linalg.rs and series.rs: the functions these entries name, not whole.
