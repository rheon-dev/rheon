**From the coordinator.** Correct the "must" points; the rest is optional but cheap ones are welcome. Tests and lists only: the faults of the library
are filed as PLAN 1071, leave that code alone. Inputs were derived by reading and ports: where the crate differs, trust the crate and say so.
Then delete this file, and any brief, list and `strip_tests.py` still on the branch, and commit with "Done: AW review" in the message.

# Review z2, batch AW (dynamic_factor): 9727d6d8d..9650bb413 (read by git, nothing built)

`aw` is `crates/rheon-core/src/dynamic_factor/aw_tests.rs`, `tol` is `scripts/mutants_tolerated.toml` (on the wave:
`scripts/mutants_tolerated/rheon-core-dynamic_factor.toml`, a new file). "(port)" is a Python port of `filter::stationary` in the code's order of sums.

## 1. Production code changed
Only `#[cfg(test)] mod aw_tests;` at the end of dynamic_factor.rs.

## Must

**A. `tol`, `stationary`, `if step <= 1e-17 * scale {`, `*` to `/`: both halves of the reason are false.**
- "a tail ... under half an ulp of" the largest entry: of the largest, yes, but another factor's variance is then many-fold off. Three factors, order 1,
  `tr = [0, 1e10, 0,  0, 0, 0,  0, 0, 0.9]`: the largest variance is 1e20, so the code stops at its second doubling and gives the third factor a
  variance of 2.9975, where `1 / (1 - 0.81)` is 5.2632. The mutant goes on and gives 5.2632 (port). The code has the fault (library fault 1).
- "both settle within the 64 doublings for every stable VAR a double can write": not so. `r = 1, p = 2, tr = [1.5630385423813382, -0.5630385423813383]` is
  stable (`1 - a1 - a2` is 1.1e-16, exactly formed). The code settles at the last doubling, the mutant does not, and answers `None` (port; 14 such in
  60,000 draws within 1e-14 of the circle). Nothing is lost by it: the code's own variance there is 1.14e18 for an exact 1.03e16.
- Change: take the entry out and let the mutant wait for the PLAN task that names fault 1. With the stop read entry by entry, the first VAR above is the
  test: `p[2 * 6 + 2]` within 1e-12 of `1 / 0.19`. If the entry must stand meanwhile, its reason has to give both inputs.

## Optional

**B. `aw`, `a_floor_is_read_against_the_weight_as_the_clock_has_aged_it`: the aged weight is held to within 0.01 of `sqrt(1/2)`.** At 400 rows and a half-life
of 200 the statistics' floor does not hold the decay back, so the ratio is `2^-0.5` to rounding. Assert it to 1e-12.

**C. Before merging, delete BRIEF.md, caught-aw.txt, survivors-aw.txt and strip_tests.py**; the branch still has them.

## Other kinds
- 2: none. The filter is held to the textbook recursion on the full covariance through faer's LU. `the_m_step_moves_the_lag_block_with_the_current_one`
  reads the scale and the shift from the M-step and holds the relation between them and the state, which is what it says.
- 3: none. 4: none; the exact equalities at 1e150 are on sums and products only, and `lin::mul` fuses nothing.
- 6: none.

## The two equivalents hold
- `step_decay`, `||` to `&&`: given parameters refuse any decay (`Decay::decays`), and `factor` is 1 for an infinite half-life and for `lam = 1`. While the
  start buffers, `sq` is 0, and `Stats::step_decay` returns `lam` before it reads the row's weight, NaN or not.
- `stationary`, column 31: the scale is finite or infinite, never NaN, and infinite is past 1e150. Where the step alone is infinite, `x` takes the infinity and
  the next scale is infinite.

## Library faults
1. **`filter::stationary` stops on the largest entry alone**, so a factor whose variance is 1e17 times smaller than another's keeps the few doublings done
   by then. Input in A; with a coupling of 1e9 and an AR of 0.99, 3.88 for 50.25. It is the covariance the filter starts from at given `params`, and
   returns to at a break, so the first rows' factor is read under too small a variance. Stop where `|step_ij| <= 1e-17 sqrt(x_ii x_jj)`. NOT in PLAN. XS.
2. Near the unit circle (within 1e-15) its variance is 110 times the exact one, by the rounding of the squarings. No practical size; not in PLAN.

## Recomputed
The 32 and 27 flat parameters and their offsets; the first try's 5 rows and 240 bytes; the two sums that are 1e300 and 1e150 to the bit; the VARs' roots
in all six cases; the pivots 1e-11 and 1e-9 against the floor 1e-10; the floors 3.5 and 3 against rows 4 and 3; 100 clock units as `2^-100`;
the AR's stationary variances.
Read whole: aw_tests.rs, filter.rs, lin.rs to `mul_t`, dynamic_factor.rs from the settings to `age`. Not read: start.rs, em.rs beyond `step_decay` and `add`,
smooth.rs, caught-aw.txt.
