# Review o, batch DP (family.rs, garch/linalg.rs, expectile, ftrl, hmm), 0537382eb..39a68b193

By git and Python (mpmath, exact rationals, a port of `unit_deviance_with` and of `HalfSpaces::dykstra`); nothing built or run. The diff also holds batch CF (label_delay, dist_fit `cdf` entry), already read in REVIEW-o-cf.md. Scripts: last-l-o/.

## Tests and lists
- family_deviance_tests.rs:128-129, the last two ROWS (p = 1.00166 and 1.00142, 4e-9 off the mean): one ulp of `expm1` or `ln_1p` moves the result by up to 1.1e-4 against the 1e-5 allowed; 18 of the 27 one-ulp combinations fail. They pass by luck of rounding, may fail on Windows, and "catch" 763:31 (`q + 1`) by the same luck. Delete both rows. Hold the rows (1000, 0.48999995100000004, 0.49) and (1000, 0.490000049, 0.49) to 1e-10 instead: the crate is within 6.5e-12 there with every call an ulp off, that mutant at least 1.1e-9 off. must
- family_deviance_tests.rs:149, the other rows by the mean: `near` = 1e-5, where the p = 1.001 rows reach 9.3e-6 at one ulp a call. Use 1e-4 for p < 1.01. must (same edit)
- mutants_equivalent/rheon-core-family.toml:182, `bend > 0.0` to `>=`: false. At p = 1e308, y = mu = 1e-5 (`check` takes any finite power) `r ln mu` is +inf and +inf + ln 0 is NaN, where the crate gives 0. Drop the entry and add the row (1e308, 1e-5, 1e-5, 0.0), which catches it. must
- project_tests.rs:80-82, `the_sweeps_end_is_judged..`: the point is held to 1e-6 absolute, but cases 0, 1, 4 and 6 have coordinates of 1e-7 and less: returning `x`, or 0, passes. Use 1e-5 times the largest |x|. The right end is within 1e-6 of it in every case; the unfinished sweeps of cases 0 and 4 are 3.7e-4 and 4.8e-5 off. must
- family_deviance_tests.rs:178, `a_deviance_at_zero_and_a_subnormal_mean_is_not_below_zero`: asserts `d >= 0`, which the wrong +inf passes. With the cure of fault 2 assert the values: 0.12619145484729447 at mu = 1e-320, 0.11694127974794136 at 5e-324 (p = 1.99). must, with the cure
- family_deviance_tests.rs:4, module docs "Left out": names the rows with y < mu only; the same fault stands at y > mu (below). Goes with the cure. must, with the cure
- mutants_equivalent/rheon-core-family.toml:165, `q > 0.0` to `>=`: "not at p < 2" is not so (p = 1 + 1e-9, mu = 1.7e308, y = 1e-16: twice the third term overflows), but both forms give the same bend there. The conclusion holds; reword. optional
- mutants_equivalent/rheon-core-family.toml:111-154, the five `at_once` entries: true; the reason leaves out mu = 0, where `at_once` is returned, +inf under each. Reword; after fault 2's cure y = 0 goes on to the log form. optional
- mutants_tolerated/rheon-core-family.toml, two entries: true (2.8e-13 at most over my 84,819 rows; entry: 1.1e-12). The kind is `below-error` rather than `rounding`, which is the last bit. optional

## Production
- Three `#[cfg(test)]` mod declarations, and hmm/factor.rs's `#[cfg(test)]` assert from `passes <= 2` to `(1..=2).contains(&passes)`. No behaviour can move.
- BRIEF.md, SURVIVORS.md, caught-dp.txt, survivors-dp.txt, strip_tests.py are at the root: drop before the merge. must

## Fault 1: real, wider than reported
`d` is +inf where the deviance is inside the doubles, for p > 3 (2/((p-1)(p-2)) and 2/(p-1) are below 1 only there). Two ends:
- y < mu (reported): y^(2-p) overflows and so does e^((2-p) l). True d = 2 y^(2-p)/((p-1)(p-2)). p = 12, y = 1.4e-31, mu = 1: inf for 6.2857e306.
- y > mu (not reported): y mu^(1-p) and (p-2) e^l overflow. True d = 2 y mu^(1-p)/(p-1). p = 12, y = 1e308, mu = 0.9: inf for 5.794e307; p = 3.5, y = 1.7e308, mu = 0.97: inf for 1.468e308.
Inputs: `var_power` > 3 with y in a narrow band: 4.3e-155 to 7.5e-155 at p = 4, 1.0e-31 to 1.5e-31 at 12, 7.9e-12 to 9.8e-12 at 30, 4.3e-6 to 4.8e-6 at 60; or y within about p of the largest double. The API takes them; no usual fit has them, and the right value is past 1e300 anyway.
- Beside it, p > 1.3e154: (1-p)(2-p) overflows, bend is inf/inf and the deviance is 0, a perfect fit (p = 1e155, y = 0.5, mu = 0.6; the truth is +inf). The same cure takes it.
Least cure, after `bend` is formed:
    if !bend.is_finite() && r < 0.0 {
        let s = if l < 0.0 { r * M::ln(y) - M::ln(p - 1.0) - M::ln(p - 2.0) }
                else { M::ln(y) + (1.0 - p) * M::ln(mu) - M::ln(p - 1.0) };
        return M::exp(LN_2 + s);
    }
The terms dropped are under 1e-300 of those kept. In the port it gives every value above to 3e-13. Written with `r ln y`, not `r l`, it keeps the `q >= 0` entry true (with `r l`, p = 4, y = 7e-155, mu = 1e200 would tell the two apart). Only results now +inf or a false 0 move.

## Fault 2: real, out of a user's reach
y = 0, 1 < p < 2, mu^(1-p) past the doubles: 0 * inf is NaN, `at_once` is +inf, and `y > 0.0` returns it. True d = 2 mu^(2-p)/(2-p), 0.126 at p = 1.99, mu = 1e-320. It needs mu subnormal and p above about 1.953. The log link clips mu to e^-30 or more; under the power link mu = eta^(1/(1-p)), so mu^(1-p) is eta, finite, and overflows only by rounding with eta at the very top of the doubles. Only a direct call of `Family::unit_deviance` meets it.
Least cure: `y > 0.0` to `y >= 0.0` at 755. The log form is right at y = 0 (l = -inf, bend = 1/r): the port gives the definition's value at every (p, mu) tried. No finite result moves. The value test above then settles 755:41.

## Recomputed
All 116 ROWS at 2300 digits (all right), the seven sets and the wedge in exact rationals (oracle within 6.2e-11 of |x|, `solved again` right in each).
Not read: garch/fit.rs `collinear`, expectile and ftrl beyond their caught lists; no test was added for them.
